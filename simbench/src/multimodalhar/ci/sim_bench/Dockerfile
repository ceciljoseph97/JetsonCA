# Self-contained benchmark image = the DiscoSim runtime image (Python, torch, DiscoSim, assets, headless OpenGL; built by
# DiscoSim's GitHub Actions) + this repository. CI does not build it (jobs run in the runtime image directly); use it to
# hand the benchmark to someone as one image:
#   docker build -f ci/sim_bench/Dockerfile -t sim-bench .
#   docker run --rm -v "$PWD/sim_bench_out:/work/sim_bench_out" sim-bench --minutes 3
ARG DISCOSIM_IMAGE=ghcr.io/ceciljoseph97/discosim-runtime
ARG DISCOSIM_VERSION=0.16.0
ARG DISCOSIM_SCOPE=multimodal
FROM ${DISCOSIM_IMAGE}:${DISCOSIM_VERSION}-${DISCOSIM_SCOPE}
COPY . /work
WORKDIR /work
ENTRYPOINT ["with-display", "python", "/work/ci/sim_bench/sim_bench.py"]
CMD ["--minutes", "3"]
