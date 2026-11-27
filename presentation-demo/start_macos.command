#!/bin/sh
# 발표용 재생 시연 실행(macOS). Finder에서 더블클릭하면 터미널에서 열리고, Ctrl+C로 종료한다.
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    PY="$c"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 이상을 찾지 못했습니다."
  echo "https://www.python.org/downloads/ 에서 macOS용 Python을 설치한 뒤 다시 실행하세요."
  printf '창을 닫으려면 Enter를 누르세요... '
  read -r _
  exit 1
fi
"$PY" serve.py "$@"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo
  echo "시연 서버가 오류로 종료되었습니다(코드 $rc). 위 안내를 확인하세요."
  printf '창을 닫으려면 Enter를 누르세요... '
  read -r _
fi
exit "$rc"
