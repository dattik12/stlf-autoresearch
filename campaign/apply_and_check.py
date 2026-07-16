# -*- coding: utf-8 -*-
"""
campaign/apply_and_check.py — STLF-LAB P6 round adım 4a.
=========================================================
Bir hipotezin `patch.diff`'ini lab çalışma ağacına uygular + L3 fast-fail
(py_compile + import smoke) yapar. Ağır compute (evaluate.py) BAŞLAMADAN önce
bozuk bir diff'i ucuza eler (LAB_PLAN §B-L3): "diff sandbox'a uygulandıktan
sonra, fold koşusundan ÖNCE py_compile + import smoke; hata → compute
harcamadan agent'a geri bildirim".

"Sandbox" burada AYRI bir kopya DEĞİL — git çalışma ağacının kendisi (L2/L4:
tek hipotez, tek anda, senkron). Başarılı bir check sonrası diff UYGULANMIŞ
olarak BIRAKILIR (evaluate.py bu haliyle çalışsın diye); round akışının
sonraki adımı (promote.py kabul ederse merge, etmezse `git reset`) kalıcı
durumu belirler. Bu script kendisi asla kalıcı bir karar VERMEZ (L9).

Ön koşullar (ikisi de yoksa ABORT, exit 1):
  - Çalışma ağacı TEMİZ olmalı (önceki bir aday geri alınmadan yenisi
    uygulanamaz — L2 atomiklik: bir anda en fazla bir hipotez uygulanmış olur).
  - Diff, L0-korumalı hiçbir dosyaya dokunmamalı (preflight.py'nin
    L0_PROTECTED listesiyle çapraz kontrol — bir agent hakem dosyalarını
    "hipotez" diye kılıfına uydurup değiştiremez).

Kullanım:
    python campaign/apply_and_check.py <id> [--round N]
    python campaign/apply_and_check.py <id> --revert     # elle geri alma (debug)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CAMPAIGN_DIR = Path(__file__).resolve().parent
LAB_ROOT = CAMPAIGN_DIR.parent
HYPO_DIR = CAMPAIGN_DIR / "hypotheses"

sys.path.insert(0, str(CAMPAIGN_DIR))
from preflight import L0_PROTECTED  # noqa: E402  (aynı liste, tekrar yazılmaz)


def _run(args: list[str], cwd: Path = LAB_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True)


def _find_hypothesis_dir(hyp_id: str, round_no: int | None) -> Path:
    if round_no is not None:
        d = HYPO_DIR / str(round_no) / hyp_id
        if not d.exists():
            print(f"[apply_and_check] HATA — bulunamadı: {d}")
            sys.exit(1)
        return d
    matches = sorted(HYPO_DIR.glob(f"*/{hyp_id}"))
    if not matches:
        print(f"[apply_and_check] HATA — '{hyp_id}' hiçbir round altında bulunamadı "
              f"({HYPO_DIR} altında ara).")
        sys.exit(1)
    if len(matches) > 1:
        print(f"[apply_and_check] HATA — '{hyp_id}' birden fazla round'da var: "
              f"{[str(m) for m in matches]}. --round ile netleştir.")
        sys.exit(1)
    return matches[0]


# Bir hipotez patch.diff'i program.md §2.3 gereği YALNIZCA bu iki dizine
# dokunabilir. "Çalışma ağacı temiz mi" kontrolü de bilerek AYNI kapsamla
# sınırlanır — genel `git status` KULLANILAMAZ, çünkü normal round akışında
# her zaman "kirli" görünen, hipotezle ilgisiz iki kaynak var: (1)
# campaign/hypotheses/<round>/<id>/ her round yeni hypothesis.md/patch.diff
# biriktirir (bookkeeping), (2) round adım 1 (diagnose.py) git-tracked
# campaign/state/DIAGNOSIS_*.md dosyalarını HER SEFERİNDE yeniden yazar. İlk
# sürüm genel `git status` kullanıyordu ve gerçek kullanımda HER ZAMAN "kirli"
# derdi (testte yakalandı) — kapsam tenant kaynağına daraltıldı.
_PATCHABLE_DIRS = ["adm live", "gdz talep"]


def _git_clean() -> bool:
    r = _run(["git", "status", "--porcelain", "--", *_PATCHABLE_DIRS])
    return r.returncode == 0 and not r.stdout.strip()


def _numstat_files(patch_path: Path) -> list[str]:
    r = _run(["git", "apply", "--numstat", str(patch_path)])
    if r.returncode != 0:
        return []
    files = []
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            files.append(parts[2].strip())
    return files


def _check_out_of_scope(touched: list[str]) -> list[str]:
    """Bir hipotez YALNIZCA tenant koduna dokunabilir (program.md §2.3). L0
    listesi bunun bir ALT kümesidir (belirli kapı dosyaları); bu kontrol daha
    geniş — campaign/ altındaki L0-DIŞI dosyalar (ör. ledger.py, build_registry.py)
    da hipotez kapsamı dışıdır, hiçbiri bir patch.diff'in hedefi olamaz."""
    return [f for f in touched
            if not any(f.replace("\\", "/").startswith(d + "/") for d in _PATCHABLE_DIRS)]


def _check_l0_violation(touched: list[str]) -> list[str]:
    """Dokunulan dosyalardan hangileri L0-korumalı? (preflight.py'nin listesiyle
    aynı yollar, campaign/ köküne göreli — touched ise LAB_ROOT'a göreli, bu
    yüzden normalize edip karşılaştırılır.)"""
    protected_abs = {str((CAMPAIGN_DIR / rel).resolve()) for rel in L0_PROTECTED}
    hits = []
    for f in touched:
        abspath = str((LAB_ROOT / f).resolve())
        if abspath in protected_abs:
            hits.append(f)
    return hits


def _py_compile(files: list[str]) -> tuple[bool, str]:
    py_files = [f for f in files if f.endswith(".py")]
    if not py_files:
        return True, "(değişen .py dosyası yok)"
    r = _run([sys.executable, "-m", "py_compile", *py_files])
    return r.returncode == 0, (r.stdout + r.stderr)


_IMPORT_SMOKE_TMPL = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_smoke_target", r"{path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
"""


def _import_smoke(files: list[str]) -> tuple[bool, str]:
    """Her değişen .py dosyasını TAZE bir alt-process'te fresh-exec eder
    (asof_regen.py'nin pipeline modüllerini yüklediği YÖNTEMLE aynı) — py_compile
    yalnızca sözdizimini kontrol eder, bu ise gerçek import/NameError'ları
    (ör. olmayan bir sembole referans) py_compile'ın KAÇIRACAĞI şekilde yakalar.
    Ayrı process kullanılır ki mevcut oturumun sys.path/modül durumu kirlenmesin."""
    py_files = [f for f in files if f.endswith(".py")]
    problems = []
    for f in py_files:
        abspath = (LAB_ROOT / f).resolve()
        code = _IMPORT_SMOKE_TMPL.format(path=str(abspath))
        r = subprocess.run([sys.executable, "-c", code], cwd=str(abspath.parent),
                           capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"--- {f} ---\n{r.stderr.strip()[-1500:]}")
    return (not problems), "\n".join(problems)


def _revert(patch_path: Path) -> None:
    _run(["git", "apply", "-R", str(patch_path)])


def apply_and_check(hyp_id: str, round_no: int | None) -> bool:
    hyp_dir = _find_hypothesis_dir(hyp_id, round_no)
    patch_path = hyp_dir / "patch.diff"
    if not patch_path.exists() or not patch_path.read_text(encoding="utf-8").strip():
        print(f"[apply_and_check] HATA — patch.diff yok/boş: {patch_path}")
        return False

    if not _git_clean():
        print("[apply_and_check] HATA — çalışma ağacı TEMİZ değil. Önceki bir "
              "aday geri alınmadan yenisi uygulanamaz (L2 atomiklik). "
              "`git status` ile kontrol et.")
        return False

    touched = _numstat_files(patch_path)
    if not touched:
        check = _run(["git", "apply", "--check", str(patch_path)])
        print(f"[apply_and_check] HATA — patch uygulanamıyor (git apply --check "
              f"başarısız):\n{check.stderr}")
        return False

    l0_hits = _check_l0_violation(touched)
    if l0_hits:
        print(f"[apply_and_check] REDDEDİLDİ — diff L0-korumalı dosyalara "
              f"dokunuyor: {l0_hits}")
        print("            Bir hipotez ancak kapıları ihlal ederek test "
              "edilebiliyorsa, o hipotez ÇÖPE ATILIR (program.md §8.6).")
        return False

    scope_hits = _check_out_of_scope(touched)
    if scope_hits:
        print(f"[apply_and_check] REDDEDİLDİ — diff kapsam DIŞI dosyalara "
              f"dokunuyor (yalnızca {_PATCHABLE_DIRS} izinli): {scope_hits}")
        return False

    apply_res = _run(["git", "apply", str(patch_path)])
    if apply_res.returncode != 0:
        print(f"[apply_and_check] HATA — git apply başarısız:\n{apply_res.stderr}")
        return False

    ok_compile, msg_compile = _py_compile(touched)
    if not ok_compile:
        print(f"[apply_and_check] FAST-FAIL (py_compile — L3):\n{msg_compile}")
        _revert(patch_path)
        print("[apply_and_check] Diff geri alındı, çalışma ağacı temiz.")
        return False

    ok_import, msg_import = _import_smoke(touched)
    if not ok_import:
        print(f"[apply_and_check] FAST-FAIL (import smoke — L3):\n{msg_import}")
        _revert(patch_path)
        print("[apply_and_check] Diff geri alındı, çalışma ağacı temiz.")
        return False

    diff_lines = sum(1 for line in patch_path.read_text(encoding="utf-8").splitlines()
                     if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
    print(f"[apply_and_check] OK — {hyp_id}: {len(touched)} dosya değişti "
          f"({diff_lines} satır +/-), py_compile+import smoke GEÇTİ.")
    print(f"                   Dokunulan: {touched}")
    if diff_lines > 50:
        print(f"[apply_and_check] UYARI — L7 basitlik bütçesi (~50 satır) aşıldı "
              f"({diff_lines} satır). promote.py bunu KABUL ETMEYECEK — böl/küçült.")
    print("[apply_and_check] Diff UYGULANMIŞ durumda bırakıldı (evaluate.py bu "
          "haliyle çalışsın diye). Kabul edilmezse: git reset --hard.")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--revert", action="store_true",
                    help="elle geri alma: patch.diff'i -R ile geri uygula (debug)")
    args = ap.parse_args()

    if args.revert:
        hyp_dir = _find_hypothesis_dir(args.id, args.round)
        _revert(hyp_dir / "patch.diff")
        print(f"[apply_and_check] '{args.id}' elle geri alındı.")
        return

    ok = apply_and_check(args.id, args.round)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
