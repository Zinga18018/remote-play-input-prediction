# Experiment design and timing

## What information is observable?

The console is a black box: only decoded video and input history are available. At the player, the latest displayed frame is already delayed; at the host, decoded frames may be newer than what the player saw, but controller observations are delayed. These are different experimental conditions and must not be mixed. The first prototype observes the player-side view and logs timestamps with one monotonic clock. Desktop grab time is not the original frame presentation timestamp; decode-preview time is not display time. Precise presentation timestamps and host/client clock offset estimation remain work to do.

## Data schema

Each compressed NPZ has time_ns (monotonic time relative to recording start), frame_time_ns (capture observation time), frames (N,64,96,3 RGB uint8), actions (N,6 float32), buttons (N,B uint8), axes, source. It is intentionally small for testing. Raw motion sensors, true event timestamps, audio, PS5 telemetry and frame IDs are not collected. The gamepad sample and frame grab happen sequentially; frame observation precedes the input timestamp. The target is ~40 Hz; actual timing is recorded, not assumed. A training sample uses 16 time-aligned controller observations spaced 25 ms apart and the latest four corresponding visual observations. History is selected at or before its requested timestamp; targets are the first observations at or after 50/100/150 ms, with a 20 ms maximum sampling mismatch. This introduces quantization error; log and tighten it when hardware permits. Windows are dropped if data is stale or missing.

## Model and calibration

History-only, CNN and patch-transformer variants use the same temporal head to predict location and scale of a Laplace distribution per control axis and horizon. This is a unimodal uncertainty proxy, not a calibrated probability of correctness or a multimodal action distribution. Validation selects an intervention threshold only if it improves aggregate MAE over persistence and the conditional harmful-intervention rate is at most 10% on validation. This is not a safety guarantee on new routes. The test set is untouched by model selection. Report stick- and trigger-specific scores, action changes, and per-session confidence intervals in a larger study. Many easy idle or held-input samples can hide failures at turns; evaluate change events separately before deployment.

## Timing example

Suppose upstream delay is 100 ms and downstream delay is 100 ms. At player time t, a model predicts an input at t+100 ms. It finishes at t+15 ms and the predicted packet could arrive at the host at t+115 ms. The actual input would arrive at t+200 ms: 85 ms earlier arrival is possible if the prediction is correct. To compensate for just upstream delay, the host should schedule a correctly timestamped predicted action no earlier than its intended execution time and replace it with real input when available. If the action was not anticipated correctly, it cannot be undone. The replay scorer only estimates a potential lead, capped at the assumed upstream delay; it does not send packets or measure true input-to-photon latency. Scheduling, asymmetric network delays, game tick/render latency and errors reduce or invalidate the benefit. An actual controller action is never delivered by this prototype.

## Roadmap for closed-loop evaluation

1. Validate native RGB and gamepad mapping on PS5 locally; log dropped samples, timestamps and overhead.
2. Collect independent offline driving sessions with diverse routes, traffic, weather and players; obtain consent.
3. Compare persistence, linear, history-only, CNN and ViT using held-out sessions and change-event metrics. Check whether visual information helps.
4. Add exact input events and presentation frame IDs at the player, plus host timestamps and clock-offset/error measurements. Compare client-side vs host-side predictions using only causally available observations.
5. Benchmark end-to-end shadow inference on RTX 4060 while encoding; collect median and p95/p99, GPU utilization, packet loss and jitter. Test with simulated WAN impairment locally before using a remote session.
6. Implement an explicitly opt-in controller adapter, bounded scheduling, sequence numbers, expiration deadlines, immediate cancellation on real input, a neutral-input disconnect watchdog and kill switch. Do not enable during online games or menus. No rollback on retail PS5. Test on a local simulator before a physical console.
7. Run a controlled study with human players and real input-to-photon measurements (high-speed camera or hardware timestamps); compare baseline vs intervention for driving error, collisions, subjective responsiveness and unintended actions. Report negative results as well.

## References and starting points

- Chiaki-py API: https://pypi.org/project/chiaki-py/0.3.4/
- Chiaki upstream minimal viewer: https://github.com/Rothen/chiaki-py/blob/337cf9953207579dcf0397142a0dc631e93c3128/examples/3_simple_stream.py
- Chiaki-ng: https://github.com/chiaki-ng/chiaki-ng
- Sunshine: https://github.com/LizardByte/Sunshine
- Moonlight: https://moonlight-stream.org/
- Action-conditional video prediction: https://arxiv.org/abs/1507.08750 (related action conditioning; this project does not synthesize video)
- Vision Transformer: https://arxiv.org/abs/2010.11929
- Minecraft Video PreTraining: https://openai.com/index/vpt/ (related learning from human gameplay)
