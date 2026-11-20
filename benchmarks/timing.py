import torch


def median_ms(fn, warmup=10, iters=20, repeats=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters)  # milliseconds per call
    samples.sort()
    return samples[len(samples) // 2]

def median_graph_ms(fn, warmup=10, iters=20, repeats=10):
    """GPU time per call: capture ``iters`` calls in one CUDA graph and time its replays.

    Replaying a graph skips the Python and launch cost of each call, which is how
    serving engines run decode steps. ``median_ms`` keeps that cost in, as Part 1 did.
    Warm-up runs on a side stream first, so Triton autotuning finishes before capture.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    samples.sort()
    return samples[len(samples) // 2]
