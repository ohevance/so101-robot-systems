# 다른 스크립트가 불러 쓰는 부분입니다(source). 결과 글을 윈도우 클립보드에 넣습니다(WSL에서만 됩니다).
copy_to_windows_clipboard() {   # copy_to_windows_clipboard <파일>
  local file="$1" powershell="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe" windows_path
  [ -x "$powershell" ] && command -v wslpath > /dev/null 2>&1 || return 1
  windows_path="$(wslpath -w "$file" 2> /dev/null)" || return 1
  case "$windows_path" in '' | *"'"*) return 1 ;; esac
  "$powershell" -NoProfile -NonInteractive -Command "Set-Clipboard -Value (Get-Content -Raw -Encoding UTF8 -LiteralPath '$windows_path')" > /dev/null 2>&1 < /dev/null
}
