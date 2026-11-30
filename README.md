# voice-minutes

회의 녹음을 **맥 안에서만** 전사하고 화자를 나눠, 읽기 좋은 전사문(HTML·Markdown)으로 만드는 도구입니다.
Apple Silicon 맥 전용입니다(mlx-whisper). 녹음은 외부 서비스로 나가지 않습니다.

## 하는 일

1. **전사**: Whisper large-v3-turbo(mlx), 단어별 시각 포함. 반복 환각을 막으려고 앞 문맥 이어 붙이기를 끕니다.
2. **화자 분리**: 1.5초 창마다 ECAPA 음성 특징을 뽑아 군집합니다. 군집별 발화량·목소리 높이·분 단위 분포·예시 문장을 `report.md`로 냅니다.
3. **이름 붙이기**: 사람이(또는 에이전트가) `report.md`를 보고 `names.json`에 군집 번호→이름을 적습니다. 이름을 안 준 군집은 가장 가까운 사람에게 합쳐집니다.
4. **정리**
   - 문장 단위 다수결로 화자를 정하고, 다른 사람이 1.5초 이상 말한 경우만 쪼갭니다.
   - "네", "맞아요", "적고 있어요" 같은 맞장구는 앞 발언 뒤에 `(이름: 네)`로 붙입니다.
   - 잡담 구간(`--drop 10:00-10:45`)과 문구(`--drop-text`)를 지웁니다.
   - 교정표(TSV)로 오인식을 고칩니다(주제별 TSV, 형식은 `examples/fixes.example.tsv`).
   - 한 사람이 길게 말하면 문장 끝에서 30초·220자 단위로 나눕니다(`--max-sec`, `--max-chars`). 이어지는 줄은 이름을 흐리게 표시합니다.
   - 네 자리 이상 숫자에 천 단위 쉼표를 넣습니다(`9000대`→`9,000대`, 연도는 그대로).

## 설치

```sh
brew install ffmpeg uv
uv tool install git+https://github.com/truth0530/voice-minutes
```

## 사용

```sh
# 1) 음성메모 찾기 (오늘 13:17 녹음)
voice-minutes find --time 13:17

# 2) 전사 + 화자 군집 (사람 수 + 1개로 군집, 남는 하나가 잡음을 흡수)
voice-minutes run "<음성파일>" -o ~/minutes/meeting1 -k 5

# 3) report.md 보고 names.json 작성
echo '{"0": "발표자", "1": "조언자", "2": "참석자A", "3": "참석자B"}' > ~/minutes/meeting1/names.json

# 4) 정리본 만들기
voice-minutes render ~/minutes/meeting1 \
  --fixes my-fixes.tsv \
  --drop 10:00-10:45 --minutes ~/minutes/meeting1/minutes.md --title "회의" --open
```

결과: `transcript.html`, `transcript.md`, `transcript.json`, `audio.m4a` (작업 폴더 안).
**회의록 탭**: `--minutes 회의록.md`를 주면 첫 탭에 회의록, 둘째 탭에 전사문이 들어갑니다. 회의록의 `[mm:ss]`는 누르면 전사문 탭으로 넘어가 그 시각부터 재생됩니다(Markdown은 제목·목록·표·굵게 정도만 지원).

**화자 이름 바꾸기**: `transcript.html`에서 이름을 누르면 새 이름을 입력하고 **이 줄만** 또는 **같은 화자 모두**를 고를 수 있습니다(Enter = 이 줄만, Shift+Enter = 같은 화자 모두). 수정은 그 브라우저에 보관되고, **수정 내용 저장**으로 받은 `edits.json`을 작업 폴더에 두면 다음 `render`부터 HTML·Markdown·JSON에 반영됩니다(`--edits`로 다른 경로 지정).

`transcript.html`의 줄을 누르면 그 시각부터 재생되고, 재생 중인 줄이 강조됩니다. HTML과 `audio.m4a`를 같은 폴더에 두세요(다른 위치면 `--audio-src`).

## 한계

- 화자 분리는 추정입니다. 짧은 맞장구나 겹쳐 말한 부분은 틀릴 수 있습니다.
- 군집 번호는 실행마다 바뀔 수 있으니 `run`을 다시 돌리면 `names.json`도 다시 확인하세요.
- 작업 폴더에는 녹음 원본(`audio.wav`)과 전사문이 들어 있습니다. 이 저장소 안에 두지 마세요(`.gitignore` 참고).

## 라이선스

MIT

## 발전시키기

단계가 함수 하나씩으로 나뉘어 있어 하나만 바꿔 끼우기 쉽습니다.

| 단계 | 함수 | 바꿔 볼 만한 것 |
|---|---|---|
| 전사 | `cmd_run` 안 `mlx_whisper.transcribe` | 다른 모델, 용어 힌트(`initial_prompt`) |
| 음성 특징 | `cmd_run` 안 ECAPA | pyannote·WeSpeaker 임베딩 |
| 군집 | `AgglomerativeClustering(ward)` | 군집 수 자동 추정, 겹침 발화 처리 |
| 화자 배정 | `cmd_render` 다수결·쪼개기 | 기준값(0.7, 1.5초) 조정 |
| 맞장구 | `FILLER`, `is_filler` | 말버릇 목록 추가 |
| 교정 | `--fixes` TSV | 주제별 교정표 |
