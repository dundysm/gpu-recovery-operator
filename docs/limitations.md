# Limitations
- The simulation reveals its faults in log text, so baseline comparisons in simulation mean nothing.
- Fault recipes are not qualified on hardware. U01 is sim-only and G04 is not available.
- The NeMo RL in-trainer vLLM (0.20.0) may not support Lightning, in which case training is blocked until the probe passes.
- The budget limits final eval size, so confidence intervals will be wide.
