//! Synthetic CPU replay. One integer and one KV lease represent a 1024-token node.
//! No GPU timings or production workload measurements are produced.
use zs_kv::{BlockPool, CacheGroupKind, KvRetentionTable, PrefixEvictionPolicy, PrefixTree};

fn main() {
    println!(
        "policy,phase,requests,requested_nodes,matched_nodes,uncached_nodes,unhit_evictions,reused_evictions,checkpoint_reclaims"
    );
    for (name, policy) in [
        ("lru", PrefixEvictionPolicy::StrictLru),
        ("2q", PrefixEvictionPolicy::TwoQ),
        ("slru", PrefixEvictionPolicy::Slru),
    ] {
        let tree = PrefixTree::new(1).expect("node");
        tree.set_requires_leaf_aux(true);
        tree.set_node_budget(312);
        tree.set_eviction_policy(policy);
        tree.set_retention_table(Some(KvRetentionTable::new_shared()));
        let kv = BlockPool::new(CacheGroupKind::GlobalAndIndex, 312);
        let aux = BlockPool::new(CacheGroupKind::RecurrentState, 255);
        let mut totals = [[0u64; 7]; 3];
        for cycle in 0..8 {
            for (phase, rounds) in [5, 20, 5].into_iter().enumerate() {
                for turn in 0..rounds {
                    for agent in 0..4 {
                        let path: Vec<i32> = if phase == 1 {
                            vec![100 + cycle * 4 + agent; 45 + turn]
                        } else {
                            let mut p = vec![1; 44];
                            p.extend(vec![10 + agent; turn + 1]);
                            p
                        };
                        let before = tree.eviction_stats();
                        let reclaims = tree.internal_aux_reclaims();
                        let mut lease = tree.match_prefix(&path);
                        let n = lease.matched_nodes();
                        for chunk in path[n..].chunks(4) {
                            while kv.available() < chunk.len() {
                                assert!(!tree.evict_lru_victims(1).is_empty());
                            }
                            while aux.available() < chunk.len() {
                                if tree.reclaim_internal_aux_leases(1) == 0 {
                                    assert!(!tree.evict_lru_victims(1).is_empty());
                                }
                            }
                            let blocks =
                                chunk.iter().map(|_| kv.allocate(1).expect("KV")).collect();
                            let checkpoints = chunk
                                .iter()
                                .map(|_| aux.allocate(1).expect("checkpoint"))
                                .collect();
                            lease = tree
                                .extend_prefix_with_aux(lease, chunk, blocks, Some(checkpoints))
                                .expect("extend");
                        }
                        assert_eq!(lease.matched_nodes(), path.len());
                        let after = tree.eviction_stats();
                        let row = [
                            1,
                            path.len() as u64,
                            n as u64,
                            (path.len() - n) as u64,
                            after.unhit_leaves - before.unhit_leaves,
                            after.reused_leaves - before.reused_leaves,
                            tree.internal_aux_reclaims() - reclaims,
                        ];
                        for (total, value) in totals[phase].iter_mut().zip(row) {
                            *total += value;
                        }
                    }
                }
            }
        }
        for (phase, [requests, nodes, hits, misses, unhit, reused, reclaims]) in
            ["shared", "independent", "resume"].into_iter().zip(totals)
        {
            println!(
                "{name},{phase},{requests},{nodes},{hits},{misses},{unhit},{reused},{reclaims}"
            );
        }
    }
}
