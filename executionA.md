# 執行過程完整指令與結果紀錄（executionA.md）

- **紀錄時間**：2026-12-23
- **作業環境**：Windows（PowerShell 5.1，使用者帳號 `KSUEDU`）
- **GitHub 儲存庫**：`https://github.com/zxc56568283-create/A141E173`
- **任務範圍**：
  1. 盤點本機所有 Python 環境、套件目錄與執行檔位置，產出 `MyPythonPackages.md`
  2. 將 `MyPythonPackages.md` 提交並推送至 GitHub 儲存庫 `zxc56568283-create/A141E173`
  3. 檢查並安裝／更新 Cloudflare（`cloudflared`、`wrangler`）、Pi（`pi`）、GitHub（`gh`）、Colab（`colab`）等 CLI 工具
  4. 整理本份執行紀錄（`executionA.md`）、4:3 重點簡報（`executionA.pptx`）與 Word 報告（`executionA.docx`）

---

## 階段一：本機 Python 環境與套件盤點

### 步驟 1-1：探索系統環境、PATH、Registry 與常見 Python 路徑

**執行指令（PowerShell）：**
```powershell
$ErrorActionPreference = 'SilentlyContinue'
Write-Output "=== ENV ==="
Write-Output "PWD: $(Get-Location)"
Write-Output "HOME: $env:USERPROFILE"
Write-Output "IS_ADMIN: $([bool]([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator))"

Write-Output "=== WHERE PYTHON ==="
Get-Command python, python3, py, pip, pip3, conda, mamba, uv, pipx, poetry -All | Select-Object Name, Source | Format-Table -AutoSize

Write-Output "=== PY LAUNCHER ==="
py -0p 2>&1

Write-Output "=== REGISTRY PYTHON ==="
$regPaths = @(
  'HKCU:\Software\Python\PythonCore\*\InstallPath',
  'HKLM:\Software\Python\PythonCore\*\InstallPath',
  'HKLM:\Software\WOW6432Node\Python\PythonCore\*\InstallPath'
)
foreach ($rp in $regPaths) {
  Get-ItemProperty $rp | ForEach-Object { Write-Output "$($_.PSPath) => $($_.ExecutablePath) | $($_.'(default)')" }
}
```

**執行結果：**
```text
=== ENV ===
PWD: C:\WINDOWS\system32
HOME: C:\Users\KSUEDU
IS_ADMIN: False

=== WHERE PYTHON ===
Name        Source
----        ------
python.exe  C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe
python.exe  C:\Users\KSUEDU\AppData\Local\Microsoft\WindowsApps\python.exe
python3.exe C:\Users\KSUEDU\AppData\Local\Microsoft\WindowsApps\python3.exe
py.exe      C:\WINDOWS\py.exe
pip.exe     C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\Scripts\pip.exe
pip3.exe    C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\Scripts\pip3.exe

=== PY LAUNCHER ===
 -3.10-64       C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe

=== COMMON PYTHON LOCATIONS ===
C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe
C:\Users\KSUEDU\.venv\Scripts\python.exe
```

---

### 步驟 1-2：擴大掃描 C 槽與 D 槽的所有虛擬環境與內建 Python

**執行指令（PowerShell）：**
```powershell
$ErrorActionPreference = 'SilentlyContinue'
Get-PSDrive -PSProvider FileSystem | Select-Object Name, Root, Used, Free | Format-Table -AutoSize
Get-ChildItem -Path "D:\" -Filter "python.exe" -Recurse -Depth 4 -Force | Select-Object -ExpandProperty FullName
foreach ($sub in @("Desktop", "Documents", "Downloads")) {
  $p = Join-Path $env:USERPROFILE $sub
  if (Test-Path $p) {
    Get-ChildItem -Path $p -Filter "python.exe" -Recurse -Depth 4 -Force | Select-Object -ExpandProperty FullName
  }
}
Get-Item "$env:LOCALAPPDATA\Microsoft\WindowsApps\python.exe" | Select-Object FullName, Length | Format-List
```

**執行結果：**
- 額外偵測到 3 個 Python 環境：
  - `D:\myFirstFastapi\.venv\Scripts\python.exe`
  - `C:\Users\KSUEDU\Desktop\stable-diffusion-webui\venv\Scripts\python.exe`
  - `C:\Program Files\LibreOffice\program\python.exe`（底層 `python-core-3.9.20\bin\python.exe`）
- 確認 `C:\Users\KSUEDU\AppData\Local\Microsoft\WindowsApps\python.exe` 為 `Length : 0` 的 Microsoft Store 執行別名佔位檔。

---

### 步驟 1-3：使用 `importlib.metadata` 逐一盤點 5 個環境的套件、目錄與執行檔

**執行指令（PowerShell 呼叫 `inspect_py.py`）：**
```powershell
$script = "C:\Users\KSUEDU\.gemini\antigravity-cli\brain\64efc675-b6ed-4ccd-8315-f64fefe42168\scratch\inspect_py.py"
$outJson = "C:\Users\KSUEDU\.gemini\antigravity-cli\brain\64efc675-b6ed-4ccd-8315-f64fefe42168\scratch\py_report.json"

$pythons = @(
  @{ Label = "全域／使用者主要 Python 3.10"; Path = "C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe" },
  @{ Label = "使用者根目錄虛擬環境 (.venv)"; Path = "C:\Users\KSUEDU\.venv\Scripts\python.exe" },
  @{ Label = "myFirstFastapi 虛擬環境"; Path = "D:\myFirstFastapi\.venv\Scripts\python.exe" },
  @{ Label = "Stable Diffusion WebUI 虛擬環境"; Path = "C:\Users\KSUEDU\Desktop\stable-diffusion-webui\venv\Scripts\python.exe" },
  @{ Label = "LibreOffice 內建 Python 3.9"; Path = "C:\Program Files\LibreOffice\program\python.exe" }
)

foreach ($item in $pythons) {
  $env:PYTHONUTF8 = "1"
  & $item.Path $script
}
```

**執行結果摘要：**
```text
OK: 全域／使用者主要 Python 3.10 | v3.10.6 | pkgs=48 | scripts=18
OK: 使用者根目錄虛擬環境 (.venv) | v3.10.6 | pkgs=17 | scripts=11
OK: myFirstFastapi 虛擬環境 | v3.10.6 | pkgs=17 | scripts=11
OK: Stable Diffusion WebUI 虛擬環境 | v3.10.6 | pkgs=120 | scripts=36
OK: LibreOffice 內建 Python 3.9 | v3.9.20 | pkgs=0 | scripts=1
Saved to C:\Users\KSUEDU\.gemini\antigravity-cli\brain\64efc675-b6ed-4ccd-8315-f64fefe42168\scratch\py_report.json
```

---

### 步驟 1-4：整理並產出 `MyPythonPackages.md`

**執行指令：**
```powershell
$env:PYTHONUTF8 = "1"
& "C:\Users\KSUEDU\AppData\Local\Programs\Python\Python310\python.exe" "C:\Users\KSUEDU\.gemini\antigravity-cli\brain\64efc675-b6ed-4ccd-8315-f64fefe42168\scratch\generate_md.py"
```

**執行結果：**
```text
Wrote C:\Users\KSUEDU\MyPythonPackages.md (306 lines, 37301 bytes)
```

- 總計收錄 **5 個 Python 環境**、**202 筆套件安裝明細**，包含各套件的版本、實際安裝目錄（已過濾 `__pycache__`/`.pyc` 並正規化路徑）以及對應在 `Scripts` 目錄下的執行檔路徑。

---

## 階段二：Git 狀態檢查與推送至 GitHub

### 步驟 2-1：定位 Git 與 GitHub CLI 執行檔並檢查登入與儲存庫狀態

**執行指令（PowerShell）：**
```powershell
$gh = "C:\Program Files\GitHub CLI\gh.exe"
$git = "C:\Program Files\Git\cmd\git.exe"

& $gh auth status 2>&1
& $gh repo list --limit 20 2>&1
Get-ChildItem "D:\A141E173" -Force | Select-Object Name, Mode, Length | Format-Table -AutoSize
& $git -C "D:\A141E173" status 2>&1
& $git -C "D:\A141E173" log -n 5 --oneline 2>&1
```

**執行結果：**
```text
github.com
  ✓ Logged in to github.com account zxc56568283-create (keyring)
  - Active account: true
  - Git operations protocol: https
  - Token scopes: 'gist', 'read:org', 'repo'

On branch main
Your branch is up to date with 'origin/main'.

Untracked files:
	MyPythonPackages.md

2b81b60 Add AGY overview and GitHub setup presentation (A141E173_AGY簡報.pptx)
7f8a740 Initial commit: add A141E173 files and 信用卡偵測 directory
```

---

### 步驟 2-2：比對檔案 SHA256 雜湊、提交並推送至 GitHub

**執行指令（PowerShell）：**
```powershell
$git = "C:\Program Files\Git\cmd\git.exe"

Get-FileHash "C:\Users\KSUEDU\MyPythonPackages.md", "D:\A141E173\MyPythonPackages.md" | Format-Table -AutoSize
& $git -C "D:\A141E173" add "MyPythonPackages.md"
& $git -C "D:\A141E173" commit -m "Add local Python environments and packages report (MyPythonPackages.md)"
& $git -C "D:\A141E173" push origin main 2>&1
& $git -C "D:\A141E173" status
& $git -C "D:\A141E173" log -n 3 --oneline
```

**執行結果：**
```text
SHA256 5FEF722E0230A114E1D2C89D9DCEFCFB1CE9B4EFBE4DF93733FD9D5528788E0B  C:\Users\KSUEDU\MyPythonPackages.md
SHA256 5FEF722E0230A114E1D2C89D9DCEFCFB1CE9B4EFBE4DF93733FD9D5528788E0B  D:\A141E173\MyPythonPackages.md

[main 7a9ead9] Add local Python environments and packages report (MyPythonPackages.md)
 1 file changed, 305 insertions(+)
 create mode 100644 MyPythonPackages.md

To https://github.com/zxc56568283-create/A141E173.git
   2b81b60..7a9ead9  main -> main

On branch main
Your branch is up to date with 'origin/main'.
nothing to commit, working tree clean
```

- 線上檢視網址：`https://github.com/zxc56568283-create/A141E173/blob/main/MyPythonPackages.md`

---

## 階段三：檢查、安裝與更新 Cloudflare、Pi、GitHub、Colab CLI

### 步驟 3-1：安裝前環境盤點（檢查已安裝版本與可用更新）

**執行指令（PowerShell）：**
```powershell
$env:Path = "C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI;C:\Program Files\nodejs;$env:APPDATA\npm;$env:Path"
foreach ($cmd in @("gh", "wrangler", "cloudflared", "pi", "colab", "colab-cli")) {
  $found = Get-Command $cmd -All -ErrorAction SilentlyContinue
  if ($found) {
    Write-Output "FOUND $cmd : $($found.Source -join ', ')"
    & $cmd --version 2>&1 | Select-Object -First 3
  } else {
    Write-Output "NOT_FOUND: $cmd"
  }
}
winget list --accept-source-agreements 2>&1 | Select-String -Pattern "GitHub|Cloudflare|wrangler|colab|pi |Node\.js|Python" -CaseSensitive:$false
```

**執行結果：**
```text
FOUND gh : C:\Program Files\GitHub CLI\gh.exe
gh version 2.106.1 (2026-12-04)
NOT_FOUND: wrangler
NOT_FOUND: cloudflared
NOT_FOUND: pi
NOT_FOUND: colab
NOT_FOUND: colab-cli

GitHub CLI  GitHub.cli  2.106.1 -> 可更新至 2.108.0 (winget)
```

---

### 步驟 3-2：安裝 `uv`、更新 GitHub CLI 至 `2.108.0`、安裝 Cloudflare `cloudflared`

**執行指令（PowerShell）：**
```powershell
# 1. 安裝 uv（用於隔離安裝 Python 3.12 與 google-colab-cli）
winget install --id astral-sh.uv --exact --silent --disable-interactivity --accept-package-agreements --accept-source-agreements

# 2. 更新既有 GitHub CLI（2.106.1 -> 2.108.0，含安全性修補）
winget upgrade --id GitHub.cli --exact --silent --disable-interactivity --accept-package-agreements --accept-source-agreements

# 3. 安裝 Cloudflare Tunnel CLI (cloudflared)
winget install --id Cloudflare.cloudflared --exact --silent --disable-interactivity --accept-package-agreements --accept-source-agreements
```

**執行結果：**
```text
astral-sh.uv 0.14.0             -> 已成功安裝（新增別名 uv, uvx, uvw）
GitHub.cli 2.106.1 -> 2.108.0   -> 已成功安裝（更新完成）
Cloudflare.cloudflared 2026.12.2 -> 已成功安裝
```

---

### 步驟 3-3：安裝 Node.js LTS 與 Google Colab CLI (`google-colab-cli`)

**執行指令（PowerShell）：**
```powershell
# 1. 安裝 Node.js LTS（提供 Cloudflare Wrangler 與 Pi CLI 所需之 Node >= 22.19 環境）
winget install --id OpenJS.NodeJS.LTS --exact --silent --disable-interactivity --accept-package-agreements --accept-source-agreements

# 2. 透過 uv 自動下載 CPython 3.12.16 並安裝 google-colab-cli 0.8.1
uv tool install --python 3.12 google-colab-cli
uv tool update-shell
```

**執行結果：**
```text
OpenJS.NodeJS.LTS v26.15.1 -> 已成功安裝
uv 0.14.0 -> Downloaded cpython-3.12.16-windows-x86_64-none
Installed 68 packages in 1.05s (+ google-colab-cli==0.8.1)
Installed 1 executable: colab (C:\Users\KSUEDU\.local\bin\colab.exe)
Updated PATH to include executable directory C:\Users\KSUEDU\.local\bin
```

> **執行備註**：在 PowerShell 5.1 預設執行原則下，直接呼叫 `npm` 會觸發 `npm.ps1 cannot be loaded because running scripts is disabled`，因此後續改以直接呼叫 `npm.cmd` 完成全域套件安裝，無需放寬系統執行原則。

---

### 步驟 3-4：透過 `npm.cmd` 安裝 Cloudflare `wrangler` 與 Pi CLI (`@earendil-works/pi-coding-agent`)

**執行指令（PowerShell）：**
```powershell
& "C:\Program Files\nodejs\npm.cmd" --version
& "C:\Program Files\nodejs\npm.cmd" install -g wrangler
& "C:\Program Files\nodejs\npm.cmd" install -g --ignore-scripts @earendil-works/pi-coding-agent
```

**執行結果：**
```text
npm 11.21.3
wrangler: added 44 packages in 10s
@earendil-works/pi-coding-agent: added 121 packages in 8s
```

---

### 步驟 3-5：全部 CLI 工具版本與執行檔位置總驗證

**執行指令（PowerShell）：**
```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:APPDATA\npm;C:\Program Files\nodejs;C:\Program Files\GitHub CLI;C:\Program Files (x86)\cloudflared;$env:Path"
gh --version
cloudflared --version
& "$env:APPDATA\npm\wrangler.cmd" --version
& "$env:APPDATA\npm\pi.cmd" --version
colab --help
```

**驗證結果總表：**

| 工具分類 | CLI 指令 | 處理動作 | 最終版本 | 執行檔位置 |
|---|---|---|---|---|
| GitHub CLI | `gh` | 已有舊版（`2.106.1`）→ **更新** | `2.108.0` | `C:\Program Files\GitHub CLI\gh.exe` |
| Cloudflare Tunnel CLI | `cloudflared` | 未安裝 → **新安裝** | `2026.12.2` | `C:\Program Files (x86)\cloudflared\cloudflared.exe` |
| Cloudflare Workers CLI | `wrangler` | 未安裝 → **新安裝** | `4.177.0` | `C:\Users\KSUEDU\AppData\Roaming\npm\wrangler.cmd` |
| Pi Coding Agent CLI | `pi` | 未安裝 → **新安裝** | `1.11.0` | `C:\Users\KSUEDU\AppData\Roaming\npm\pi.cmd` |
| Google Colab CLI | `colab` | 未安裝 → **新安裝** | `0.8.1` | `C:\Users\KSUEDU\.local\bin\colab.exe` |
| 前置相依：Node.js LTS | `node` / `npm.cmd` | 未安裝 → **新安裝** | `v26.15.1` / `11.21.3` | `C:\Program Files\nodejs\node.exe` |
| 前置相依：uv | `uv` | 未安裝 → **新安裝** | `0.14.0` | `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_*\uv.exe` |

> **使用提示**：
> - 重新開啟終端機視窗後，所有新增的 PATH 路徑（`uv`、`colab`、`node`、`cloudflared`）即會自動生效。
> - 在 PowerShell 預設執行原則下，若呼叫 `wrangler` 或 `pi` 出現 `.ps1` 指令碼封鎖訊息，可直接改輸入 `wrangler.cmd` / `pi.cmd`，或執行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。
> - 若後續使用 `wrangler dev` 需要本地 Workers Runtime，可執行 `npm.cmd install -g --allow-scripts=esbuild,workerd wrangler` 啟用原生二進位安裝腳本。

---

## 階段四：產出交付檔案總覽

| 檔案名稱 | 路徑 | 說明 |
|---|---|---|
| `MyPythonPackages.md` | `D:\A141E173\MyPythonPackages.md` | 本機 5 個 Python 環境與 202 筆套件完整目錄及執行檔清單（已推送至 GitHub） |
| `executionA.md` | `D:\A141E173\executionA.md` | 本份完整執行指令與結果紀錄（Markdown） |
| `executionA.pptx` | `D:\A141E173\executionA.pptx` | 4:3 簡報版重點整理（12 頁，<= 20 頁） |
| `executionA.docx` | `D:\A141E173\executionA.docx` | 完整執行指令與結果 Word 報告（DOCX） |
