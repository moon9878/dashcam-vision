#!/bin/sh
# 발표용 재생 시연 실행(Linux). Ctrl+C로 종료한다. 실행 권한이 없으면: sh start_linux.sh
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    PY="$c"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 이상을 찾지 못했습니다. 배포판 패키지 관리자나 https://www.python.org/downloads/ 로 설치한 뒤 다시 실행하세요."
  [ -t 0 ] && { printf 'Enter를 누르면 종료합니다... '; read -r _; }
  exit 1
fi
"$PY" serve.py "$@"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo
  echo "시연 서버가 오류로 종료되었습니다(코드 $rc). 위 안내를 확인하세요."
  [ -t 0 ] && { printf 'Enter를 누르면 종료합니다... '; read -r _; }
fi
exit "$rc"
