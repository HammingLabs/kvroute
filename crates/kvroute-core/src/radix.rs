//! 64-shard block-aligned Radix-tree prefix-affinity index with mirror LRU eviction.

use crate::types::{BlockHash, ReplicaId, TokenCount};
use parking_lot::RwLock;
use smallvec::SmallVec;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of independent lock-striped shards keyed by `first_block_hash % NUM_SHARDS`.
pub const NUM_SHARDS: usize = 64;

/// Compact snapshot of a shard-wide index state for telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixStats {
    /// Total live nodes across all 64 shards.
    pub total_nodes: usize,
    /// Cumulative evicted nodes across all 64 shards.
    pub total_evictions: u64,
}

/// Batched index update emitted asynchronously after a replica accepts a request.
#[derive(Debug, Clone)]
pub struct IndexUpdate {
    /// Target replica that cached these blocks in GPU HBM.
    pub replica_id: ReplicaId,
    /// Chained block hashes for the prompt prefix.
    pub blocks: Vec<BlockHash>,
}

#[derive(Debug)]
struct ReplicaSlot {
    id: ReplicaId,
    kv_block_capacity: usize,
    /// FIFO/LRU ring of `(shard_idx, block_path_tail_hash, prefix_depth_blocks)` approximated via
    /// per-replica tracked leaf paths so we can expire stale replica entries when GPU HBM fills.
    live_blocks: usize,
    /// Ordered touch queue of `(shard_idx, full_prefix_hash)` for mirror HBM eviction.
    eviction_queue: VecDeque<(usize, BlockHash)>,
    /// Current live logical tick per prefix hash owned by this replica (stale queue entries skipped).
    live_prefix_ticks: HashMap<BlockHash, u64>,
}

#[derive(Debug)]
struct RadixNode {
    /// Compressed edge segment of 1 or more chained block hashes.
    edge: SmallVec<[BlockHash; 8]>,
    /// Replicas currently holding the prefix ending at this node: `(replica_slot, last_touch_tick)`.
    replicas: SmallVec<[(u16, u64); 8]>,
    /// Last touch tick for shard-level cold-node eviction.
    last_touch: u64,
    /// Children indexed by the first `BlockHash` of each child edge.
    children: HashMap<BlockHash, usize>,
    /// Parent arena index (`None` for virtual root).
    parent: Option<usize>,
    /// Whether this arena slot is active.
    alive: bool,
}

#[derive(Debug)]
struct ShardState {
    nodes: Vec<RadixNode>,
    free_list: Vec<usize>,
    live_nodes: usize,
    evictions: u64,
    /// Direct map from terminal `BlockHash` -> node index for O(1) replica HBM expiry.
    hash_to_node: HashMap<BlockHash, usize>,
}

impl ShardState {
    fn new() -> Self {
        let root = RadixNode {
            edge: SmallVec::new(),
            replicas: SmallVec::new(),
            last_touch: 0,
            children: HashMap::new(),
            parent: None,
            alive: true,
        };
        Self {
            nodes: vec![root],
            free_list: Vec::new(),
            live_nodes: 0, // exclude virtual root from cap
            evictions: 0,
            hash_to_node: HashMap::new(),
        }
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        self.live_nodes += 1;
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn touch_replica(node: &mut RadixNode, slot: u16, tick: u64) {
        node.last_touch = tick;
        for entry in &mut node.replicas {
            if entry.0 == slot {
                entry.1 = tick;
                return;
            }
        }
        node.replicas.push((slot, tick));
    }

    /// Insert or refresh `blocks` for `slot` at logical `tick`.
    /// Returns the number of newly cached blocks (blocks where `slot` was not already present).
    fn insert(&mut self, blocks: &[BlockHash], slot: u16, tick: u64, max_nodes: usize) -> usize {
        if blocks.is_empty() {
            return 0;
        }
        let mut cur = 0_usize;
        let mut pos = 0_usize;
        let mut newly_added_blocks = 0_usize;

        while pos < blocks.len() {
            let first = blocks[pos];
            let Some(&child_idx) = self.nodes[cur].children.get(&first) else {
                // Create a new compressed leaf edge for remaining blocks
                let remaining = &blocks[pos..];
                let mut edge = SmallVec::with_capacity(remaining.len());
                edge.extend_from_slice(remaining);
                let mut replicas = SmallVec::new();
                replicas.push((slot, tick));
                let terminal = remaining[remaining.len() - 1];
                let new_idx = self.alloc_node(RadixNode {
                    edge,
                    replicas,
                    last_touch: tick,
                    children: HashMap::new(),
                    parent: Some(cur),
                    alive: true,
                });
                self.nodes[cur].children.insert(first, new_idx);
                self.hash_to_node.insert(terminal, new_idx);
                newly_added_blocks += remaining.len();
                self.enforce_cap(max_nodes);
                return newly_added_blocks;
            };

            // Measure common prefix with child's compressed edge
            let common = {
                let edge = &self.nodes[child_idx].edge;
                let max_cmp = edge.len().min(blocks.len() - pos);
                let mut k = 0;
                while k < max_cmp && edge[k] == blocks[pos + k] {
                    k += 1;
                }
                k
            };

            let edge_len = self.nodes[child_idx].edge.len();
            if common == edge_len {
                // Full edge match: mark replica membership along intermediate node too
                let already_present = self.nodes[child_idx]
                    .replicas
                    .iter()
                    .any(|(s, _)| *s == slot);
                if !already_present {
                    newly_added_blocks += edge_len;
                }
                Self::touch_replica(&mut self.nodes[child_idx], slot, tick);
                pos += edge_len;
                cur = child_idx;
            } else {
                // Split compressed edge at `common`
                let split_suffix: SmallVec<[BlockHash; 8]> = self.nodes[child_idx].edge[common..]
                    .iter()
                    .copied()
                    .collect();
                let split_prefix: SmallVec<[BlockHash; 8]> = self.nodes[child_idx].edge[..common]
                    .iter()
                    .copied()
                    .collect();
                let suffix_first = split_suffix[0];
                let split_terminal = split_prefix[split_prefix.len() - 1];

                // Inherit existing replicas from child onto the split prefix node
                let mut split_replicas = self.nodes[child_idx].replicas.clone();
                let already_present = split_replicas.iter().any(|(s, _)| *s == slot);
                if already_present {
                    for entry in &mut split_replicas {
                        if entry.0 == slot {
                            entry.1 = tick;
                        }
                    }
                } else {
                    newly_added_blocks += common;
                    split_replicas.push((slot, tick));
                }
                let child_last = self.nodes[child_idx].last_touch.max(tick);

                let mut split_children = HashMap::new();
                split_children.insert(suffix_first, child_idx);

                let split_idx = self.alloc_node(RadixNode {
                    edge: split_prefix,
                    replicas: split_replicas,
                    last_touch: child_last,
                    children: split_children,
                    parent: Some(cur),
                    alive: true,
                });

                // Rewire parent -> split -> child
                self.nodes[cur].children.insert(first, split_idx);
                self.nodes[child_idx].edge = split_suffix;
                self.nodes[child_idx].parent = Some(split_idx);
                self.hash_to_node.insert(split_terminal, split_idx);

                pos += common;
                cur = split_idx;
            }
        }

        self.enforce_cap(max_nodes);
        newly_added_blocks
    }

    /// Zero-allocation hot-path lookup returning deepest live matched blocks per replica slot.
    fn lookup(&self, blocks: &[BlockHash], num_replicas: usize) -> SmallVec<[(u16, u32); 16]> {
        let mut best: SmallVec<[u32; 16]> = SmallVec::new();
        best.resize(num_replicas, 0);

        let mut cur = 0_usize;
        let mut pos = 0_usize;

        while pos < blocks.len() {
            let first = blocks[pos];
            let Some(&child_idx) = self.nodes[cur].children.get(&first) else {
                break;
            };
            let child = &self.nodes[child_idx];
            if !child.alive {
                break;
            }
            let max_cmp = child.edge.len().min(blocks.len() - pos);
            let mut common = 0;
            while common < max_cmp && child.edge[common] == blocks[pos + common] {
                common += 1;
            }
            if common == 0 {
                break;
            }
            let matched_blocks = (pos + common) as u32;
            for &(slot, _) in &child.replicas {
                let s = usize::from(slot);
                if s < best.len() && matched_blocks > best[s] {
                    best[s] = matched_blocks;
                }
            }
            if common < child.edge.len() {
                // Diverged mid-edge: cannot descend further
                break;
            }
            pos += common;
            cur = child_idx;
        }

        let mut out = SmallVec::with_capacity(num_replicas);
        for (slot, &cnt) in best.iter().enumerate() {
            if cnt > 0 {
                out.push((slot as u16, cnt));
            }
        }
        out
    }

    /// Expire a single replica's membership from the node identified by `terminal_hash`
    /// and prune leaf nodes that become empty.
    fn expire_replica_prefix(&mut self, terminal_hash: BlockHash, slot: u16) -> usize {
        let Some(&node_idx) = self.hash_to_node.get(&terminal_hash) else {
            return 0;
        };
        if !self.nodes[node_idx].alive {
            return 0;
        }
        let before = self.nodes[node_idx].replicas.len();
        self.nodes[node_idx].replicas.retain(|(s, _)| *s != slot);
        if self.nodes[node_idx].replicas.len() == before {
            return 0;
        }
        let freed_blocks = self.nodes[node_idx].edge.len();
        self.prune_if_empty_leaf(node_idx);
        freed_blocks
    }

    fn prune_if_empty_leaf(&mut self, mut idx: usize) {
        while idx != 0 {
            let should_remove = self.nodes[idx].alive
                && self.nodes[idx].children.is_empty()
                && self.nodes[idx].replicas.is_empty();
            if !should_remove {
                break;
            }
            let parent = self.nodes[idx].parent;
            let first = self.nodes[idx].edge.first().copied();
            let last = self.nodes[idx].edge.last().copied();
            self.nodes[idx].alive = false;
            self.nodes[idx].edge.clear();
            self.nodes[idx].replicas.clear();
            self.free_list.push(idx);
            self.live_nodes = self.live_nodes.saturating_sub(1);
            self.evictions += 1;

            if let Some(term) = last {
                if self.hash_to_node.get(&term) == Some(&idx) {
                    self.hash_to_node.remove(&term);
                }
            }
            if let (Some(p), Some(f)) = (parent, first) {
                if self.nodes[p].children.get(&f) == Some(&idx) {
                    self.nodes[p].children.remove(&f);
                }
                idx = p;
            } else {
                break;
            }
        }
    }

    /// Enforce hard `max_nodes` per shard by evicting the coldest leaf node(s).
    fn enforce_cap(&mut self, max_nodes: usize) {
        while self.live_nodes > max_nodes {
            // Find the coldest alive leaf node
            let mut coldest_idx: Option<usize> = None;
            let mut coldest_tick = u64::MAX;
            for (idx, node) in self.nodes.iter().enumerate().skip(1) {
                if node.alive && node.children.is_empty() && node.last_touch < coldest_tick {
                    coldest_tick = node.last_touch;
                    coldest_idx = Some(idx);
                }
            }
            let Some(victim) = coldest_idx else {
                break;
            };
            self.nodes[victim].replicas.clear();
            self.prune_if_empty_leaf(victim);
        }
    }
}

/// Sharded, bounded, block-aligned Radix-tree prefix-affinity index.
#[derive(Debug)]
pub struct ShardedRadixIndex {
    kv_block_size: u32,
    max_nodes_per_shard: usize,
    shards: Vec<RwLock<ShardState>>,
    replicas: RwLock<Vec<ReplicaSlot>>,
    replica_lookup: RwLock<HashMap<ReplicaId, u16>>,
    clock: AtomicU64,
}

impl ShardedRadixIndex {
    /// Construct a new 64-shard index for a pool with the given block size and per-shard node cap.
    pub fn new(kv_block_size: usize, max_nodes_per_shard: usize) -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(RwLock::new(ShardState::new()));
        }
        Self {
            kv_block_size: u32::try_from(kv_block_size.max(1)).unwrap_or(16),
            max_nodes_per_shard: max_nodes_per_shard.max(1),
            shards,
            replicas: RwLock::new(Vec::new()),
            replica_lookup: RwLock::new(HashMap::new()),
            clock: AtomicU64::new(1),
        }
    }

    /// Register a fast-tier replica with its approximate GPU HBM KV-block capacity.
    pub fn register_replica(&self, id: ReplicaId, kv_block_capacity: usize) -> u16 {
        let mut lookup = self.replica_lookup.write();
        if let Some(&slot) = lookup.get(&id) {
            return slot;
        }
        let mut reps = self.replicas.write();
        let slot = u16::try_from(reps.len()).unwrap_or(u16::MAX);
        reps.push(ReplicaSlot {
            id: id.clone(),
            kv_block_capacity: kv_block_capacity.max(1),
            live_blocks: 0,
            eviction_queue: VecDeque::new(),
            live_prefix_ticks: HashMap::new(),
        });
        lookup.insert(id, slot);
        slot
    }

    fn shard_for(first: BlockHash) -> usize {
        (first.0 as usize) % NUM_SHARDS
    }

    /// Insert/touch a prompt's block hashes for `replica_id`, enforcing both per-shard node caps
    /// and per-replica approximate HBM LRU capacity.
    pub fn insert_blocks(&self, replica_id: &ReplicaId, blocks: &[BlockHash]) {
        if blocks.is_empty() {
            return;
        }
        let Some(slot) = self.replica_lookup.read().get(replica_id).copied() else {
            return;
        };
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);
        let shard_idx = Self::shard_for(blocks[0]);
        let added_blocks = {
            let mut shard = self.shards[shard_idx].write();
            shard.insert(blocks, slot, tick, self.max_nodes_per_shard)
        };

        // Update mirror HBM LRU tracking and expire oldest prefixes if replica exceeds HBM cap
        let terminal = blocks[blocks.len() - 1];
        let mut to_expire: SmallVec<[(usize, BlockHash); 4]> = SmallVec::new();
        {
            let mut reps = self.replicas.write();
            if let Some(rep) = reps.get_mut(usize::from(slot)) {
                rep.live_blocks += added_blocks;
                rep.live_prefix_ticks.insert(terminal, tick);
                rep.eviction_queue.push_back((shard_idx, terminal));

                while rep.live_blocks > rep.kv_block_capacity {
                    let Some((old_shard, old_term)) = rep.eviction_queue.pop_front() else {
                        break;
                    };
                    // Skip stale duplicates if this prefix was refreshed more recently
                    if rep.live_prefix_ticks.get(&old_term) == Some(&tick) && old_term == terminal {
                        break;
                    }
                    rep.live_prefix_ticks.remove(&old_term);
                    to_expire.push((old_shard, old_term));
                    // Decrement optimistically; exact count adjusted below
                    rep.live_blocks = rep.live_blocks.saturating_sub(1);
                }
            }
        }

        for (exp_shard, exp_term) in to_expire {
            let freed = self.shards[exp_shard]
                .write()
                .expire_replica_prefix(exp_term, slot);
            if freed > 1 {
                let mut reps = self.replicas.write();
                if let Some(rep) = reps.get_mut(usize::from(slot)) {
                    rep.live_blocks = rep.live_blocks.saturating_sub(freed - 1);
                }
            }
        }
    }

    /// Apply a micro-batch of asynchronous index updates cleanly.
    pub fn apply_batch(&self, updates: &[IndexUpdate]) {
        for upd in updates {
            self.insert_blocks(&upd.replica_id, &upd.blocks);
        }
    }

    /// Hot-path read-only lookup returning deepest matched token count per replica.
    pub fn lookup_prefix_matches(
        &self,
        blocks: &[BlockHash],
    ) -> SmallVec<[(ReplicaId, TokenCount); 16]> {
        if blocks.is_empty() {
            return SmallVec::new();
        }
        let shard_idx = Self::shard_for(blocks[0]);
        let replica_ids: SmallVec<[ReplicaId; 16]> = {
            let reps = self.replicas.read();
            reps.iter().map(|r| r.id.clone()).collect()
        };
        if replica_ids.is_empty() {
            return SmallVec::new();
        }
        let matched = {
            let shard = self.shards[shard_idx].read();
            shard.lookup(blocks, replica_ids.len())
        };
        let mut out = SmallVec::with_capacity(matched.len());
        for (slot, blk_cnt) in matched {
            if let Some(rep_id) = replica_ids.get(usize::from(slot)) {
                out.push((
                    rep_id.clone(),
                    TokenCount(blk_cnt.saturating_mul(self.kv_block_size)),
                ));
            }
        }
        out
    }

    /// Return aggregate live nodes and eviction counts across all 64 shards.
    pub fn stats(&self) -> RadixStats {
        let mut total_nodes = 0_usize;
        let mut total_evictions = 0_u64;
        for shard in &self.shards {
            let guard = shard.read();
            total_nodes += guard.live_nodes;
            total_evictions += guard.evictions;
        }
        RadixStats {
            total_nodes,
            total_evictions,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn mk_chain(vals: &[u64]) -> Vec<BlockHash> {
        let mut out = Vec::with_capacity(vals.len());
        let mut acc = 0x9E37_79B9_7F4A_7C15_u64;
        for &v in vals {
            acc = xxhash_rust::xxh3::xxh3_64(&[acc.to_le_bytes(), v.to_le_bytes()].concat());
            out.push(BlockHash(acc));
        }
        out
    }

    #[test]
    fn shared_prefix_split_and_exact_deepest_match() {
        let idx = ShardedRadixIndex::new(16, 1024);
        let r0 = ReplicaId::new("r0");
        let r1 = ReplicaId::new("r1");
        idx.register_replica(r0.clone(), 4096);
        idx.register_replica(r1.clone(), 4096);

        let p_a = mk_chain(&[1, 2, 3, 4, 5]);
        let p_b = mk_chain(&[1, 2, 3, 9, 10]);

        idx.insert_blocks(&r0, &p_a);
        idx.insert_blocks(&r1, &p_b);

        // Querying p_a should match 5 blocks (80 tok) on r0 and 3 blocks (48 tok) on r1!
        let matches = idx.lookup_prefix_matches(&p_a);
        let map: HashMap<_, _> = matches.into_iter().collect();
        assert_eq!(map.get(&r0), Some(&TokenCount(80)));
        assert_eq!(map.get(&r1), Some(&TokenCount(48)));
    }

    #[test]
    fn hard_shard_node_cap_is_never_exceeded() {
        let idx = ShardedRadixIndex::new(16, 8);
        let r0 = ReplicaId::new("r0");
        idx.register_replica(r0.clone(), 100_000);

        for i in 0..200_u64 {
            let p = mk_chain(&[1, i + 10, i + 1000]);
            idx.insert_blocks(&r0, &p);
        }
        // Every shard must stay <= 8 nodes
        for shard in &idx.shards {
            assert!(shard.read().live_nodes <= 8);
        }
        assert!(idx.stats().total_evictions > 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn radix_lookup_matches_naive_prefix_oracle(
            ops in prop::collection::vec(
                (0_u8..3, prop::collection::vec(0_u64..4, 1..6)),
                1..25
            )
        ) {
            let idx = ShardedRadixIndex::new(16, 4096);
            let reps = [ReplicaId::new("r0"), ReplicaId::new("r1"), ReplicaId::new("r2")];
            for r in &reps {
                idx.register_replica(r.clone(), 100_000);
            }

            let mut oracle: HashMap<ReplicaId, Vec<Vec<BlockHash>>> = HashMap::new();
            for (r_idx, seq) in ops {
                let rep = &reps[usize::from(r_idx)];
                let chain = mk_chain(&seq);
                idx.insert_blocks(rep, &chain);
                oracle.entry(rep.clone()).or_default().push(chain.clone());

                let got: HashMap<_, _> = idx.lookup_prefix_matches(&chain).into_iter().collect();
                for r in &reps {
                    let expected_blocks = oracle.get(r).map_or(0, |list| {
                        list.iter()
                            .map(|stored| {
                                stored
                                    .iter()
                                    .zip(chain.iter())
                                    .take_while(|(a, b)| a == b)
                                    .count()
                            })
                            .max()
                            .unwrap_or(0)
                    });
                    let got_tokens = got.get(r).copied().unwrap_or(TokenCount(0)).0;
                    prop_assert_eq!(got_tokens, (expected_blocks as u32) * 16);
                }
            }
        }
    }
}
