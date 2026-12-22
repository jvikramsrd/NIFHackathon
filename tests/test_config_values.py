def test_device_is_torch_device():
    import torch
    import config as CFG
    assert isinstance(CFG.DEVICE, torch.device)


def test_stage1_config_is_self_consistent():
    import config as CFG
    cfg = CFG.STAGE1
    assert len(cfg["class_weights"]) == cfg["num_classes"]
    assert len(cfg["class_names"]) == cfg["num_classes"]
    assert cfg["arch"] == "MAnet"
    assert cfg["batch_size"] * cfg["grad_accum"] >= 16
    # Loss weights must be positive and should sum to ~1.
    total = sum(cfg[k] for k in ("focal_weight", "lovasz_weight", "boundary_weight", "dice_weight"))
    assert abs(total - 1.0) < 1e-6


def test_checkpoint_paths_are_single_source_of_truth():
    import config as CFG
    assert CFG.STAGE1["encoder"] in CFG.STAGE1_CKPT.name
    assert CFG.STAGE1_CKPT.parent == CFG.CKPT_DIR
    assert CFG.STAGE2A_CKPT.parent == CFG.CKPT_DIR
    assert CFG.STAGE2B_CKPT == CFG.STAGE2B_RUN_DIR / "weights" / "best.pt"
    assert CFG.STAGE2B["model_variant"] in CFG.STAGE2B_RUN_DIR.name


def test_stage2a_thresholds_cover_all_classes():
    import config as CFG
    thr = CFG.STAGE2A["stage2a_conf_thresh"]
    assert set(thr) == set(CFG.STAGE2A["class_names"])


def test_stage2b_detection_tiling_leaves_room_for_objects():
    import config as CFG
    cfg = CFG.STAGE2B
    # Overlap must exceed the largest annotated box (2 * buffer) so each object
    # lies completely inside at least one tile, but stay below half the tile.
    largest_box = 2 * max(cfg["class_buffer_px"].values())
    assert cfg["overlap"] >= largest_box
    assert cfg["overlap"] <= cfg["img_size"] // 2
    assert set(cfg["class_conf_thresh"]) == set(cfg["class_names"])


def test_no_dead_config_keys_for_removed_features():
    import config as CFG
    for key in ("use_arcface", "use_sam", "ensemble_ckpts"):
        assert key not in CFG.STAGE2A
    for key in ("use_swa", "swa_lr"):
        assert key not in CFG.STAGE1


def test_new_preprocessing_and_crop_options_exist():
    import config as CFG
    assert CFG.STAGE1["line_buffer_px"] > 0 and CFG.STAGE1["point_buffer_px"] > 0
    assert CFG.STAGE1["building_seed_prominence_px"] > 0
    assert CFG.STAGE2A["crop_contrast_mode"] in ("luminance", "per_channel")
