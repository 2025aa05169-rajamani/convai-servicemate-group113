"""Monthly cost model (Task 5c). Owner: M4.

Self-hosted: cost = GPU-hours needed for the workload x cloud GPU $/hour.
TODO[M4]: measure tokens/s and latency per model from the log; GPU-seconds per turn = sum(latency_ms)/1000;
          assumed workload (e.g. 300 conversations/day, avg turns/conv from log), GPU utilisation
          assumption, instance price ($/h, state source+date); before/after optimisation.
          Also report an API-equivalent price for reference (state assumption).
"""
GPU_HOURLY_USD = None   # TODO[M4]: e.g. price of the cloud GPU instance used
PRICES_PER_M = {}       # optional API-equivalent reference prices (input, output) per 1M tokens
