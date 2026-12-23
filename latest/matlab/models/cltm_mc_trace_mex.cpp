/*
 * cltm_mc_trace_mex.cpp
 * Same CLTM trial as cltm_mc_mex, plus two summaries from those same trials.
 * No extra random draws, so the activation counts match the original kernel
 * for the same graph, seeds, and rng_seeds.
 *
 *   [pos, neg, credit, frontier] = cltm_mc_trace_mex(rp, ci, av, seed_state, useAsync, rng_seeds)
 *
 * credit(i)    mean number of finally positive nodes whose influence root is i
 * frontier(i)  fraction of trials in which inactive i has a positive in-neighbor
 */

#include "mex.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace {

struct CsrGraph {
    const std::int32_t* rp;
    const std::int32_t* ci;
    const double* av;
    int n;
};

struct InEdge {
    int src;
    double w;
};

struct TrialBuffers {
    std::vector<std::int8_t> state;
    std::vector<std::uint8_t> active;
    std::vector<double> th;
    std::vector<double> in_p;
    std::vector<double> in_n;
    std::vector<int> cand;
    std::vector<int> new_pos;
    std::vector<int> new_neg;
    std::vector<int> parent;

    void ensure(int n)
    {
        const auto un = static_cast<std::size_t>(n);
        state.resize(un);
        active.resize(un);
        th.resize(un);
        in_p.resize(un);
        in_n.resize(un);
        cand.resize(un);
        new_pos.resize(un);
        new_neg.resize(un);
        parent.assign(un, -1);
    }
};

inline void add_row(double* inout, const CsrGraph& g, int node)
{
    const std::int32_t a = g.rp[node];
    const std::int32_t b = g.rp[node + 1];
    for (std::int32_t e = a; e < b; ++e) {
        inout[g.ci[e]] += g.av[e];
    }
}

inline int decide_state(double in_p, double in_n, double th,
                        std::mt19937& rng,
                        std::uniform_real_distribution<double>& U)
{
    const bool cross_p = (in_p >= th);
    const bool cross_n = (in_n >= th);
    if (cross_p && !cross_n) {
        return 1;
    }
    if (!cross_p && cross_n) {
        return -1;
    }
    if (cross_p && cross_n) {
        const double d = in_p - in_n;
        if (d > 0.0) {
            return 1;
        }
        if (d < 0.0) {
            return -1;
        }
        return (U(rng) > 0.5) ? 1 : -1;
    }
    return 0;
}

void seed_inputs(const CsrGraph& g, TrialBuffers& b)
{
    std::fill(b.in_p.begin(), b.in_p.end(), 0.0);
    std::fill(b.in_n.begin(), b.in_n.end(), 0.0);
    for (int i = 0; i < g.n; ++i) {
        if (b.state[static_cast<std::size_t>(i)] == 1) {
            add_row(b.in_p.data(), g, i);
        } else if (b.state[static_cast<std::size_t>(i)] == -1) {
            add_row(b.in_n.data(), g, i);
        }
    }
}

int positive_parent(const std::vector<InEdge>& incoming, const TrialBuffers& b, int node)
{
    int parent = -1;
    double best = -1.0;
    for (const InEdge& e : incoming) {
        if (e.src == node) {
            continue;
        }
        if (b.state[static_cast<std::size_t>(e.src)] == 1 && e.w > best) {
            best = e.w;
            parent = e.src;
        }
    }
    return parent;
}

void note_positive(const std::vector<std::vector<InEdge>>& incoming, TrialBuffers& b, int node)
{
    b.parent[static_cast<std::size_t>(node)] = positive_parent(incoming[static_cast<std::size_t>(node)], b, node);
}

void init_trial(const CsrGraph& g, const double* seed_state, TrialBuffers& b,
                std::mt19937& rng, std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    std::fill(b.parent.begin(), b.parent.end(), -1);
    for (int i = 0; i < n; ++i) {
        const double s = seed_state[i];
        std::int8_t st = 0;
        if (s > 0.5) {
            st = 1;
        } else if (s < -0.5) {
            st = -1;
        }
        b.state[static_cast<std::size_t>(i)] = st;
        b.active[static_cast<std::size_t>(i)] = (st != 0) ? 1 : 0;
        b.th[static_cast<std::size_t>(i)] = U(rng);
    }
    seed_inputs(g, b);
}

void run_async(const CsrGraph& g, const std::vector<std::vector<InEdge>>& incoming,
               TrialBuffers& b, std::mt19937& rng,
               std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    const int max_sweeps = n * 8;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int n_cand = 0;
        for (int i = 0; i < n; ++i) {
            if (b.active[static_cast<std::size_t>(i)] == 0) {
                b.cand[static_cast<std::size_t>(n_cand++)] = i;
            }
        }
        if (n_cand == 0) {
            break;
        }
        for (int i = n_cand - 1; i > 0; --i) {
            std::uniform_int_distribution<int> dist(0, i);
            const int j = dist(rng);
            std::swap(b.cand[static_cast<std::size_t>(i)],
                      b.cand[static_cast<std::size_t>(j)]);
        }
        bool changed = false;
        for (int z = 0; z < n_cand; ++z) {
            const int c = b.cand[static_cast<std::size_t>(z)];
            const auto uc = static_cast<std::size_t>(c);
            const int ns = decide_state(b.in_p[uc], b.in_n[uc], b.th[uc], rng, U);
            if (ns == 0) {
                continue;
            }
            b.state[uc] = static_cast<std::int8_t>(ns);
            b.active[uc] = 1;
            changed = true;
            if (ns == 1) {
                note_positive(incoming, b, c);
                add_row(b.in_p.data(), g, c);
            } else {
                add_row(b.in_n.data(), g, c);
            }
        }
        if (!changed) {
            break;
        }
    }
}

void run_sync(const CsrGraph& g, const std::vector<std::vector<InEdge>>& incoming,
              TrialBuffers& b, std::mt19937& rng,
              std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    const int max_pass = n * 5;
    for (int pass = 0; pass < max_pass; ++pass) {
        int n_pos = 0;
        int n_neg = 0;
        for (int c = 0; c < n; ++c) {
            if (b.active[static_cast<std::size_t>(c)] != 0) {
                continue;
            }
            const auto uc = static_cast<std::size_t>(c);
            const int ns = decide_state(b.in_p[uc], b.in_n[uc], b.th[uc], rng, U);
            if (ns == 1) {
                b.new_pos[static_cast<std::size_t>(n_pos++)] = c;
            } else if (ns == -1) {
                b.new_neg[static_cast<std::size_t>(n_neg++)] = c;
            }
        }
        if (n_pos == 0 && n_neg == 0) {
            break;
        }
        for (int k = 0; k < n_pos; ++k) {
            const int c = b.new_pos[static_cast<std::size_t>(k)];
            b.state[static_cast<std::size_t>(c)] = 1;
            b.active[static_cast<std::size_t>(c)] = 1;
            note_positive(incoming, b, c);
            add_row(b.in_p.data(), g, c);
        }
        for (int k = 0; k < n_neg; ++k) {
            const int c = b.new_neg[static_cast<std::size_t>(k)];
            b.state[static_cast<std::size_t>(c)] = -1;
            b.active[static_cast<std::size_t>(c)] = 1;
            add_row(b.in_n.data(), g, c);
        }
    }
}

void accumulate_trace(const std::vector<std::vector<InEdge>>& incoming, const TrialBuffers& b,
                      double* credit, double* frontier)
{
    const int n = static_cast<int>(b.state.size());
    for (int i = 0; i < n; ++i) {
        if (b.state[static_cast<std::size_t>(i)] != 1) {
            continue;
        }
        int x = i;
        for (int guard = 0; guard < n; ++guard) {
            const int p = b.parent[static_cast<std::size_t>(x)];
            if (p < 0) {
                break;
            }
            x = p;
        }
        credit[x] += 1.0;
    }
    for (int c = 0; c < n; ++c) {
        if (b.active[static_cast<std::size_t>(c)] != 0) {
            continue;
        }
        for (const InEdge& e : incoming[static_cast<std::size_t>(c)]) {
            if (b.state[static_cast<std::size_t>(e.src)] == 1) {
                frontier[c] += 1.0;
                break;
            }
        }
    }
}

const std::int32_t* as_int32(const mxArray* a)
{
    if (mxGetClassID(a) != mxINT32_CLASS) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:Type", "rp/ci must be int32.");
    }
    return static_cast<const std::int32_t*>(mxGetData(a));
}

const double* as_double(const mxArray* a)
{
    if (!mxIsDouble(a) || mxIsComplex(a)) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:Type", "Expected real double array.");
    }
    return mxGetPr(a);
}

std::vector<std::uint32_t> read_seeds(const mxArray* a)
{
    const mwSize n = mxGetNumberOfElements(a);
    std::vector<std::uint32_t> seeds(static_cast<std::size_t>(n));
    if (mxGetClassID(a) == mxUINT32_CLASS) {
        const auto* p = static_cast<const std::uint32_t*>(mxGetData(a));
        std::copy(p, p + n, seeds.begin());
        return seeds;
    }
    if (mxIsDouble(a) && !mxIsComplex(a)) {
        const double* p = mxGetPr(a);
        for (mwSize i = 0; i < n; ++i) {
            seeds[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(p[i]);
        }
        return seeds;
    }
    mexErrMsgIdAndTxt("MOIM:CltmTrace:Type", "rng_seeds must be uint32 or double.");
    return seeds;
}

std::vector<std::vector<InEdge>> build_incoming(const CsrGraph& g)
{
    std::vector<std::vector<InEdge>> incoming(static_cast<std::size_t>(g.n));
    for (int i = 0; i < g.n; ++i) {
        for (std::int32_t e = g.rp[i]; e < g.rp[i + 1]; ++e) {
            incoming[static_cast<std::size_t>(g.ci[e])].push_back(InEdge{i, g.av[e]});
        }
    }
    return incoming;
}

}  // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    if (nrhs != 6) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:Nargin",
                          "Usage: [pos,neg,credit,frontier] = cltm_mc_trace_mex(rp,ci,av,seed_state,useAsync,rng_seeds)");
    }
    const std::int32_t* rp = as_int32(prhs[0]);
    const std::int32_t* ci = as_int32(prhs[1]);
    const double* av = as_double(prhs[2]);
    const double* seed_state = as_double(prhs[3]);
    const mwSize rp_n = mxGetNumberOfElements(prhs[0]);
    const int n = static_cast<int>(rp_n - 1);
    if (n <= 0 || static_cast<mwSize>(n) != mxGetNumberOfElements(prhs[3])) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:Size", "seed_state length must equal numel(rp)-1.");
    }
    const mwSize nnz = mxGetNumberOfElements(prhs[1]);
    if (mxGetNumberOfElements(prhs[2]) != nnz || rp[0] != 0 || rp[n] != static_cast<std::int32_t>(nnz)) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:CSR", "Invalid CSR.");
    }
    const bool use_async = (mxGetScalar(prhs[4]) != 0.0);
    const std::vector<std::uint32_t> seeds = read_seeds(prhs[5]);
    const mwSize n_mc = static_cast<mwSize>(seeds.size());
    if (n_mc < 1) {
        mexErrMsgIdAndTxt("MOIM:CltmTrace:Seed", "rng_seeds must be non-empty.");
    }

    const CsrGraph g{rp, ci, av, n};
    const std::vector<std::vector<InEdge>> incoming = build_incoming(g);

    plhs[0] = mxCreateDoubleMatrix(n_mc, 1, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(n_mc, 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(n, 1, mxREAL);
    plhs[3] = mxCreateDoubleMatrix(n, 1, mxREAL);
    double* pos = mxGetPr(plhs[0]);
    double* neg = mxGetPr(plhs[1]);
    double* credit = mxGetPr(plhs[2]);
    double* frontier = mxGetPr(plhs[3]);
    std::fill(credit, credit + n, 0.0);
    std::fill(frontier, frontier + n, 0.0);

    TrialBuffers buf;
    buf.ensure(n);
    std::vector<double> credit_one(static_cast<std::size_t>(n));
    std::vector<double> frontier_one(static_cast<std::size_t>(n));
    for (mwSize m = 0; m < n_mc; ++m) {
        std::mt19937 rng(seeds[static_cast<std::size_t>(m)]);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        init_trial(g, seed_state, buf, rng, U);
        if (use_async) {
            run_async(g, incoming, buf, rng, U);
        } else {
            run_sync(g, incoming, buf, rng, U);
        }
        int p = 0;
        int q = 0;
        for (int i = 0; i < n; ++i) {
            const std::int8_t st = buf.state[static_cast<std::size_t>(i)];
            if (st == 1) {
                ++p;
            } else if (st == -1) {
                ++q;
            }
        }
        pos[m] = static_cast<double>(p);
        neg[m] = static_cast<double>(q);
        std::fill(credit_one.begin(), credit_one.end(), 0.0);
        std::fill(frontier_one.begin(), frontier_one.end(), 0.0);
        accumulate_trace(incoming, buf, credit_one.data(), frontier_one.data());
        for (int i = 0; i < n; ++i) {
            credit[i] += credit_one[static_cast<std::size_t>(i)];
            frontier[i] += frontier_one[static_cast<std::size_t>(i)];
        }
    }
    const double inv = 1.0 / static_cast<double>(n_mc);
    for (int i = 0; i < n; ++i) {
        credit[i] *= inv;
        frontier[i] *= inv;
    }
    (void)nlhs;
}
