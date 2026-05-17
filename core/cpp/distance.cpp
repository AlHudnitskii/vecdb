#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <queue>
#include <limits>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <atomic>
#include <immintrin.h>

namespace py = pybind11;

inline float fast_rsqrt(float x) {
    __m128 v = _mm_set_ss(x);
    v = _mm_rsqrt_ss(v);
    float r = _mm_cvtss_f32(v);
    r = r * (1.5f - 0.5f * x * r * r);
    return r;
}

inline float cos_dist(const float* a, const float* b, int dim) {
    __m256 vdot = _mm256_setzero_ps();
    __m256 vna = _mm256_setzero_ps();
    __m256 vnb = _mm256_setzero_ps();

    int i = 0;
    for (; i <= dim - 8; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vdot = _mm256_fmadd_ps(va, vb, vdot);
        vna = _mm256_fmadd_ps(va, va, vna);
        vnb = _mm256_fmadd_ps(vb, vb, vnb);
    }

    float buf[8];
    float fdot = 0, fna = 0, fnb = 0;

    _mm256_storeu_ps(buf, vdot);
    for (int j = 0; j < 8; j++) fdot += buf[j];
    _mm256_storeu_ps(buf, vna);
    for (int j = 0; j < 8; j++) fna += buf[j];
    _mm256_storeu_ps(buf, vnb);
    for (int j = 0; j < 8; j++) fnb += buf[j];

    for (; i < dim; i++) {
        fdot += a[i] * b[i];
        fna += a[i] * a[i];
        fnb += b[i] * b[i];
    }

    float denom_sq = fna * fnb;
    if (denom_sq <= 0) return 1.0f;
    return 1.0f - fdot * fast_rsqrt(denom_sq);
}

py::array_t<float> batch_distances(
    py::array_t<float> query,
    py::array_t<float> matrix
) {
    auto q = query.unchecked<1>();
    auto m = matrix.unchecked<2>();
    int n = m.shape(0);
    int dim = m.shape(1);

    auto result = py::array_t<float>(n);
    auto r = result.mutable_unchecked<1>();

    for (int i = 0; i < n; i++) {
        r(i) = cos_dist(&q(0), &m(i, 0), dim);
    }
    return result;
}

py::array_t<int> select_neighbors(
    py::array_t<float> query,
    py::array_t<float> candidates_matrix,
    py::array_t<int> candidate_ids,
    py::array_t<float> full_matrix,
    py::array_t<int> candidate_rows,
    int M
) {
    auto q = query.unchecked<1>();
    auto cm = candidates_matrix.unchecked<2>();
    auto ci = candidate_ids.unchecked<1>();
    auto fm = full_matrix.unchecked<2>();
    auto cr = candidate_rows.unchecked<1>();

    int n = cm.shape(0);
    int dim = cm.shape(1);

    std::unordered_map<int, int> id_to_row;
    id_to_row.reserve(n);
    for (int i = 0; i < n; i++) id_to_row[ci(i)] = cr(i);

    std::vector<std::pair<float, int>> scored(n);
    for (int i = 0; i < n; i++) {
        scored[i] = {cos_dist(&q(0), &cm(i, 0), dim), ci(i)};
    }
    std::sort(scored.begin(), scored.end());

    std::vector<int> result;
    std::vector<int> result_rows;
    result.reserve(M);
    result_rows.reserve(M);

    for (auto& [dist, node_id] : scored) {
        if ((int)result.size() >= M) break;

        auto it = id_to_row.find(node_id);
        if (it == id_to_row.end()) continue;
        int node_row = it->second;

        if (result.empty()) {
            result.push_back(node_id);
            result_rows.push_back(node_row);
            continue;
        }

        float min_d = std::numeric_limits<float>::max();
        const float* node_ptr = &fm(node_row, 0);
        for (int sel_row : result_rows) {
            float d = cos_dist(node_ptr, &fm(sel_row, 0), dim);
            if (d < min_d) min_d = d;
        }

        if (dist < min_d) {
            result.push_back(node_id);
            result_rows.push_back(node_row);
        }
    }

    auto out = py::array_t<int>(result.size());
    auto r = out.mutable_unchecked<1>();
    for (int i = 0; i < (int)result.size(); i++) r(i) = result[i];
    return out;
}

struct HNSWGraph {
    std::vector<std::vector<std::vector<int>>> layers;
    std::vector<std::mutex> node_locks;
    std::mutex graph_mutex;
    int entry_point = -1;
    int max_layer = -1;

    void ensure_layer(int lc, int n_nodes) {
        while ((int)layers.size() <= lc) layers.emplace_back();
        while ((int)layers[lc].size() < n_nodes) layers[lc].emplace_back();
    }

    void ensure_locks(int n_nodes) {
        if ((int)node_locks.size() < n_nodes) {
            node_locks = std::vector<std::mutex>(n_nodes + 1024);
        }
    }

    py::list export_layers() const {
        py::list result;
        for (const auto& layer : layers) {
            py::list layer_list;
            for (const auto& neighbors : layer) {
                layer_list.append(neighbors);
            }
            result.append(layer_list);
        }
        return result;
    }

    void import_layers(py::list data) {
        layers.clear();
        for (auto layer_obj : data) {
            py::list layer_list = layer_obj.cast<py::list>();
            std::vector<std::vector<int>> layer;
            for (auto nbrs_obj : layer_list) {
                layer.push_back(nbrs_obj.cast<std::vector<int>>());
            }
            layers.push_back(layer);
        }
    }

    void add_node_to_layer(int lc, int node_id, const std::vector<int>& nbrs) {
        ensure_layer(lc, node_id + 1);
        layers[lc][node_id] = nbrs;
    }

    void add_neighbor_to_layer(int lc, int node_id, int nb_id) {
        ensure_layer(lc, node_id + 1);
        layers[lc][node_id].push_back(nb_id);
    }

    void add_neighbor_locked(int lc, int node_id, int nb_id) {
        std::lock_guard<std::mutex> lock(node_locks[node_id]);
        ensure_layer(lc, node_id + 1);
        layers[lc][node_id].push_back(nb_id);
    }

    void set_neighbors_in_layer(int lc, int node_id, const std::vector<int>& nbrs) {
        ensure_layer(lc, node_id + 1);
        layers[lc][node_id] = nbrs;
    }

    void set_neighbors_locked(int lc, int node_id, const std::vector<int>& nbrs) {
        std::lock_guard<std::mutex> lock(node_locks[node_id]);
        ensure_layer(lc, node_id + 1);
        layers[lc][node_id] = nbrs;
    }

    int get_neighbor_count(int lc, int node_id) const {
        if (lc >= (int)layers.size()) return 0;
        if (node_id >= (int)layers[lc].size()) return 0;
        return (int)layers[lc][node_id].size();
    }

    int get_neighbor_count_locked(int lc, int node_id) {
        std::lock_guard<std::mutex> lock(node_locks[node_id]);
        return get_neighbor_count(lc, node_id);
    }

    std::vector<int> get_neighbors(int lc, int node_id) const {
        if (lc >= (int)layers.size()) return {};
        if (node_id >= (int)layers[lc].size()) return {};
        return layers[lc][node_id];
    }

    std::vector<int> get_neighbors_locked(int lc, int node_id) {
        std::lock_guard<std::mutex> lock(node_locks[node_id]);
        return get_neighbors(lc, node_id);
    }

    std::vector<std::pair<float, int>> search_layer_cpp(
        const float* query,
        int entry_id,
        int ef,
        int lc,
        const float* matrix,
        const int* node_to_row,
        int dim
    ) const {
        using P = std::pair<float, int>;

        auto dist = [&](int node_id) -> float {
            int row = node_to_row[node_id];
            return cos_dist(query, matrix + (long long)row * dim, dim);
        };

        std::vector<bool> visited(entry_id + 1024, false);
        auto mark = [&](int id) {
            if (id >= (int)visited.size()) visited.resize(id + 1024, false);
            visited[id] = true;
        };
        auto is_visited = [&](int id) -> bool {
            return id < (int)visited.size() && visited[id];
        };
        mark(entry_id);

        float ed = dist(entry_id);

        std::priority_queue<P, std::vector<P>, std::greater<P>> cands;
        std::priority_queue<P> results;

        cands.push({ed, entry_id});
        results.push({ed, entry_id});

        while (!cands.empty()) {
            auto [c_dist, c_id] = cands.top();
            cands.pop();

            float worst = results.top().first;
            if (c_dist > worst) break;

            if (lc >= (int)layers.size()) continue;
            if (c_id >= (int)layers[lc].size()) continue;

            const auto& neighbors = layers[lc][c_id];
            int nbr_count = (int)neighbors.size();

            for (int i = 0; i < nbr_count; i++) {
                int n_id = neighbors[i];

                if (i + 1 < nbr_count) {
                    int next_row = node_to_row[neighbors[i + 1]];
                    _mm_prefetch(
                        (const char*)(matrix + (long long)next_row * dim),
                        _MM_HINT_T0
                    );
                }

                if (is_visited(n_id)) continue;
                mark(n_id);

                float n_dist = dist(n_id);
                worst = results.top().first;

                if (n_dist < worst || (int)results.size() < ef) {
                    cands.push({n_dist, n_id});
                    results.push({n_dist, n_id});
                    if ((int)results.size() > ef) results.pop();
                }
            }
        }

        std::vector<P> out;
        while (!results.empty()) {
            out.push_back(results.top());
            results.pop();
        }
        std::sort(out.begin(), out.end());
        return out;
    }


    void insert_batch(
        const float* full_matrix,
        const int* node_to_row,
        const std::vector<int>& batch_node_ids,
        const std::vector<int>& batch_levels,
        int dim,
        int M,
        int M_max0,
        int ef_construction,
        int n_threads
    ) {
        int batch_size = (int)batch_node_ids.size();

        int max_node_id = *std::max_element(batch_node_ids.begin(), batch_node_ids.end());
        ensure_locks(max_node_id + 1024);

        struct InsertPlan {
            int node_id;
            int level;
            int ep;
            std::vector<std::vector<std::pair<float,int>>> found_per_layer;
        };

        std::vector<InsertPlan> plans(batch_size);

        std::vector<std::thread> threads;
        std::atomic<int> idx(0);

        auto search_worker = [&]() {
            while (true) {
                int i = idx.fetch_add(1);
                if (i >= batch_size) break;

                int node_id = batch_node_ids[i];
                int level = batch_levels[i];
                plans[i].node_id = node_id;
                plans[i].level = level;

                int cur_ep = entry_point;
                if (cur_ep < 0) {
                    plans[i].ep = -1;
                    continue;
                }
                plans[i].ep = cur_ep;

                int cur_max = max_layer;

                for (int lc = cur_max; lc > level; lc--) {
                    auto found = search_layer_cpp(
                        full_matrix + (long long)node_to_row[node_id] * dim,
                        cur_ep, 1, lc, full_matrix, node_to_row, dim
                    );
                    if (!found.empty()) cur_ep = found[0].second;
                }

                plans[i].found_per_layer.resize(std::min(level, cur_max) + 1);
                for (int lc = std::min(level, cur_max); lc >= 0; lc--) {
                    auto found = search_layer_cpp(
                        full_matrix + (long long)node_to_row[node_id] * dim,
                        cur_ep, ef_construction, lc, full_matrix, node_to_row, dim
                    );
                    if (!found.empty()) cur_ep = found[0].second;
                    plans[i].found_per_layer[lc] = found;
                }
            }
        };

        for (int t = 0; t < n_threads; t++) {
            threads.emplace_back(search_worker);
        }
        for (auto& t : threads) t.join();

        for (int i = 0; i < batch_size; i++) {
            auto& plan = plans[i];
            int node_id = plan.node_id;
            int level = plan.level;

            if (plan.ep < 0) {
                std::lock_guard<std::mutex> lock(graph_mutex);
                ensure_layer(0, node_id + 1);
                if (entry_point < 0) {
                    entry_point = node_id;
                    max_layer = level;
                }
                continue;
            }

            for (int lc = (int)plan.found_per_layer.size() - 1; lc >= 0; lc--) {
                auto& found = plan.found_per_layer[lc];
                if (found.empty()) continue;

                int cur_M = (lc == 0) ? M_max0 : M;

                std::vector<int> neighbors;
                std::vector<int> result_rows;
                neighbors.reserve(cur_M);

                for (auto& [dist, nb_id] : found) {
                    if ((int)neighbors.size() >= cur_M) break;
                    if (neighbors.empty()) {
                        neighbors.push_back(nb_id);
                        result_rows.push_back(node_to_row[nb_id]);
                        continue;
                    }
                    float min_d = std::numeric_limits<float>::max();
                    const float* node_ptr = full_matrix + (long long)node_to_row[nb_id] * dim;
                    for (int sel_row : result_rows) {
                        float d = cos_dist(node_ptr, full_matrix + (long long)sel_row * dim, dim);
                        if (d < min_d) min_d = d;
                    }
                    if (dist < min_d) {
                        neighbors.push_back(nb_id);
                        result_rows.push_back(node_to_row[nb_id]);
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(node_locks[node_id]);
                    ensure_layer(lc, node_id + 1);
                    layers[lc][node_id] = neighbors;
                }

                for (int nb_id : neighbors) {
                    std::lock_guard<std::mutex> lock(node_locks[nb_id]);
                    ensure_layer(lc, nb_id + 1);
                    layers[lc][nb_id].push_back(node_id);

                    if ((int)layers[lc][nb_id].size() > cur_M) {
                        auto& nbr_list = layers[lc][nb_id];
                        std::vector<std::pair<float,int>> cands;
                        cands.reserve(nbr_list.size());
                        const float* nb_ptr = full_matrix + (long long)node_to_row[nb_id] * dim;
                        for (int x : nbr_list) {
                            cands.push_back({cos_dist(nb_ptr, full_matrix + (long long)node_to_row[x] * dim, dim), x});
                        }
                        std::sort(cands.begin(), cands.end());

                        std::vector<int> pruned;
                        std::vector<int> pruned_rows;
                        pruned.reserve(cur_M);
                        for (auto& [d, xid] : cands) {
                            if ((int)pruned.size() >= cur_M) break;
                            if (pruned.empty()) {
                                pruned.push_back(xid);
                                pruned_rows.push_back(node_to_row[xid]);
                                continue;
                            }
                            float min_d = std::numeric_limits<float>::max();
                            const float* xptr = full_matrix + (long long)node_to_row[xid] * dim;
                            for (int sr : pruned_rows) {
                                float dd = cos_dist(xptr, full_matrix + (long long)sr * dim, dim);
                                if (dd < min_d) min_d = dd;
                            }
                            if (d < min_d) {
                                pruned.push_back(xid);
                                pruned_rows.push_back(node_to_row[xid]);
                            }
                        }
                        nbr_list = pruned;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock(graph_mutex);
                if (level > max_layer) {
                    max_layer = level;
                    entry_point = node_id;
                }
            }
        }
    }
};

PYBIND11_MODULE(distance_cpp, m) {
    m.def("batch_distances", &batch_distances);
    m.def("select_neighbors", &select_neighbors);

    py::class_<HNSWGraph>(m, "HNSWGraph")
        .def(py::init<>())
        .def("ensure_layer", &HNSWGraph::ensure_layer)
        .def("ensure_locks", &HNSWGraph::ensure_locks)
        .def("export_layers", &HNSWGraph::export_layers)
        .def("import_layers", &HNSWGraph::import_layers)
        .def("add_node_to_layer", &HNSWGraph::add_node_to_layer)
        .def("add_neighbor_to_layer", &HNSWGraph::add_neighbor_to_layer)
        .def("add_neighbor_locked", &HNSWGraph::add_neighbor_locked)
        .def("set_neighbors_in_layer", &HNSWGraph::set_neighbors_in_layer)
        .def("set_neighbors_locked", &HNSWGraph::set_neighbors_locked)
        .def("get_neighbor_count", &HNSWGraph::get_neighbor_count)
        .def("get_neighbor_count_locked", &HNSWGraph::get_neighbor_count_locked)
        .def("get_neighbors", &HNSWGraph::get_neighbors)
        .def("get_neighbors_locked", &HNSWGraph::get_neighbors_locked)
        .def("insert_batch", [](
            HNSWGraph& self,
            py::array_t<float> full_matrix,
            py::array_t<int> node_to_row,
            std::vector<int> batch_node_ids,
            std::vector<int> batch_levels,
            int M,
            int M_max0,
            int ef_construction,
            int n_threads
        ) {
            auto fm = full_matrix.unchecked<2>();
            auto n2r = node_to_row.unchecked<1>();
            self.insert_batch(
                &fm(0, 0), &n2r(0),
                batch_node_ids, batch_levels,
                (int)fm.shape(1),
                M, M_max0, ef_construction,
                n_threads
            );
        })
        .def("search_layer", [](
            const HNSWGraph& self,
            py::array_t<float> query,
            int entry_id,
            int ef,
            int lc,
            py::array_t<float> full_matrix,
            py::array_t<int> node_to_row
        ) {
            auto q = query.unchecked<1>();
            auto fm = full_matrix.unchecked<2>();
            auto n2r = node_to_row.unchecked<1>();

            auto raw = self.search_layer_cpp(
                &q(0), entry_id, ef, lc,
                &fm(0, 0), &n2r(0),
                (int)fm.shape(1)
            );

            py::list result;
            for (auto& [dist, node_id] : raw) {
                result.append(py::make_tuple(dist, node_id));
            }
            return result;
        })
        .def_readwrite("entry_point", &HNSWGraph::entry_point)
        .def_readwrite("max_layer", &HNSWGraph::max_layer);
}
