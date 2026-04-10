FROM vllm/vllm-openai:latest

# EXAONE-4.5 requires a transformers fork that has the architecture wired in.
# Track upstream vLLM releases — when EXAONE-4.5 lands in mainline transformers,
# this layer can be removed and the profile can switch back to vllm/vllm-openai:latest.
RUN pip install --no-deps --force-reinstall \
    git+https://github.com/nuxlear/transformers.git@add-exaone4_5

# Sanity check: transformers must still import after the swap.
RUN python -c "import transformers; print('transformers', transformers.__version__)"
