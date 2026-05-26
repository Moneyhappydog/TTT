from scripts.smoke_allmem_0_6b import build_arg_parser, make_allmem_config, validate_args


def test_smoke_script_builds_allmem_config_without_loading_model():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--base-model",
            "/tmp/qwen",
            "--seq-len",
            "64",
            "--batch-size",
            "1",
            "--window-size",
            "16",
            "--num-sinks",
            "2",
            "--chunk-size",
            "8",
            "--mem-dim",
            "32",
            "--n-mem-heads",
            "4",
            "--no-conv1d",
            "--local-files-only",
        ]
    )
    validate_args(args)
    cfg = make_allmem_config(args)
    assert cfg.base_model_name_or_path == "/tmp/qwen"
    assert cfg.window_size == 16
    assert cfg.num_sinks == 2
    assert cfg.chunk_size == 8
    assert cfg.mem_dim == 32
    assert cfg.n_mem_heads == 4
    assert not cfg.use_conv1d
