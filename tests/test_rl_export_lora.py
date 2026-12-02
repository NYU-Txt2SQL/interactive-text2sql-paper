"""Check the adapter export's arguments and folder checks, which need no torch or PEFT."""

import subprocess
import sys

import pytest

from interactive_text2sql.rl import export_lora


@pytest.fixture
def folders(tmp_path):
    base = tmp_path / "base"
    adapter = tmp_path / "lora_adapter"
    base.mkdir()
    adapter.mkdir()
    (base / "config.json").write_text("{}")
    for name in export_lora.ADAPTER_FILES:
        (adapter / name).write_text("")
    return base, adapter, tmp_path / "model"


def test_arguments_default_to_bf16_without_overwriting():
    args = export_lora.parse_args(["--base", "b", "--adapter", "a", "--output", "o"])
    assert (str(args.base), str(args.adapter), str(args.output)) == ("b", "a", "o")
    assert args.dtype == "bf16" and args.overwrite is False


@pytest.mark.parametrize("missing", ["--base", "--adapter", "--output"])
def test_each_folder_argument_is_required(missing, capsys):
    argv = ["--base", "b", "--adapter", "a", "--output", "o"]
    at = argv.index(missing)
    with pytest.raises(SystemExit):
        export_lora.parse_args(argv[:at] + argv[at + 2 :])
    assert missing in capsys.readouterr().err


def test_an_unknown_dtype_is_refused():
    with pytest.raises(SystemExit):
        export_lora.parse_args(["--base", "b", "--adapter", "a", "--output", "o", "--dtype", "q4"])


def test_complete_folders_pass_the_check(folders):
    export_lora.check_paths(*folders)


def test_a_folder_without_a_model_config_is_not_a_base(folders):
    base, adapter, output = folders
    (base / "config.json").unlink()
    with pytest.raises(ValueError, match="config.json"):
        export_lora.check_paths(base, adapter, output)


def test_a_checkpoint_folder_is_not_an_adapter(folders):
    base, adapter, output = folders
    (adapter / "adapter_model.safetensors").unlink()
    with pytest.raises(ValueError, match="adapter_model.safetensors missing.*lora_adapter"):
        export_lora.check_paths(base, adapter, output)


def test_the_output_may_not_replace_the_base_or_adapter(folders):
    base, adapter, _ = folders
    for output in (base, adapter):
        with pytest.raises(ValueError, match="base or adapter"):
            export_lora.check_paths(base, adapter, output, overwrite=True)


def test_a_filled_output_folder_needs_overwrite(folders):
    base, adapter, output = folders
    output.mkdir()
    export_lora.check_paths(base, adapter, output)
    (output / "model.safetensors").write_text("")
    with pytest.raises(ValueError, match="--overwrite"):
        export_lora.check_paths(base, adapter, output)
    export_lora.check_paths(base, adapter, output, overwrite=True)


def test_bad_folders_end_the_command_before_the_merge_starts(folders, capsys, monkeypatch):
    base, adapter, output = folders
    (base / "config.json").unlink()
    monkeypatch.setattr(export_lora, "merge", lambda *args: pytest.fail("merge started"))
    code = export_lora.main(
        ["--base", str(base), "--adapter", str(adapter), "--output", str(output)]
    )
    assert code == 2
    assert "export_lora: No base model" in capsys.readouterr().err
    assert not output.exists()


def test_the_command_reports_the_merged_folder(folders, capsys, monkeypatch):
    base, adapter, output = folders
    calls = []
    monkeypatch.setattr(export_lora, "merge", lambda *args: calls.append(args) or 0.5)
    argv = ["--base", str(base), "--adapter", str(adapter), "--output", str(output)]
    assert export_lora.main(argv + ["--dtype", "fp32"]) == 0
    assert calls == [(base, adapter, output, "fp32")]
    printed = capsys.readouterr().out
    assert str(output) in printed and "0.500" in printed


def test_importing_the_module_loads_no_training_library():
    code = (
        "import sys; import interactive_text2sql.rl.export_lora; "
        "print(sorted({'torch', 'peft', 'transformers', 'safetensors'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, check=True
    )
    assert result.stdout.strip() == "[]"
