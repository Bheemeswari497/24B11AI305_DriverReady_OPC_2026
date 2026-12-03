from pathlib import Path

def test_day9_scaffold_files_exist():
    assert Path("bot.py").exists()
    assert Path("integrations/sheets_store.py").exists()
    assert Path("integrations/email_service.py").exists()
