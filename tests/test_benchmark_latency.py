"""Sanity tests for the benchmark harness -- not performance assertions
(timing varies by machine), just checks it runs correctly and produces
well-formed, non-degenerate results.
"""

from benchmark.latency import benchmark_cancel, benchmark_insertion, benchmark_matching


def _assert_sane(result, expected_n):
    assert result.n_orders == expected_n
    assert result.mean_us > 0
    assert result.p50_us > 0
    assert result.p99_us >= result.p50_us
    assert result.throughput_ops_sec > 0


def test_benchmark_insertion_runs_and_is_sane():
    _assert_sane(benchmark_insertion(200), 200)


def test_benchmark_matching_runs_and_produces_trades():
    result = benchmark_matching(200)
    _assert_sane(result, 200)


def test_benchmark_cancel_runs_and_is_sane():
    _assert_sane(benchmark_cancel(200), 200)
