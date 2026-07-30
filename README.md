# Cooling Tower RAG PoC

냉각탑 지식을 두 단계로 수집하고, PDF와 Concept Card를 Chroma Vector DB에
적재해 Ollama 기반 RAG 답변을 생성하는 Streamlit PoC입니다.

## 주요 화면

- `10_dashboard.py`: Category·지식 파이프라인·PDF·Vector DB 관리
- `09_app.py`: 최종 사용자 질문과 RAG 답변

관리 흐름은 다음과 같습니다.

```text
Category
  → 1차 Teacher 응답
  → 여러 Seed
  → Seed별 2차 질문 4개
  → 상세 응답 4개
  → Concept Card
  → Vector DB
```

## 설치

Python 가상환경을 만들고 패키지를 설치합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows에서는 다음 명령으로 가상환경을 활성화합니다.

```powershell
.venv\Scripts\activate
```

`.env.example`을 `.env`로 복사한 뒤 사용할 API Key를 입력합니다.

```dotenv
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GEMINI_API_KEY=
```

Ollama를 설치하고 기본 모델을 준비합니다.

```bash
ollama pull gemma3:4b
ollama pull gemma3:12b
```

## 실행

관리 대시보드:

```bash
streamlit run 10_dashboard.py
```

사용자용 RAG 앱:

```bash
streamlit run 09_app.py
```

대시보드에서 Category를 추가하고, 1차 질문부터 Seed 검증과 2차 질문,
Concept Card 생성까지 순서대로 실행할 수 있습니다. PDF는 `Vector DB`
화면에서 직접 업로드할 수 있습니다.

## CLI 실행 순서

```bash
python 01_student_agent.py failure_modes --student-model gemma3:12b
python 02_teacher_connector.py failure_modes --teacher gpt
python 03_build_seed_repository.py failure_modes --teacher gpt
python 04_generate_detail_prompt.py high_approach \
  --category failure_modes \
  --student-model gemma3:12b \
  --card-type failure_mode
python 05_collect_detail_knowledge.py high_approach \
  --category failure_modes \
  --teacher gpt
python 06_build_concept_card.py high_approach \
  --category failure_modes \
  --teacher gpt \
  --card-type failure_mode
python 07_ingest_documents.py
python 08_ingest.py
```

## 공개 저장소에 포함되지 않는 데이터

다음 경로는 `.gitignore`로 제외됩니다.

- `.env`: API Key
- `documents/`: 사용자가 업로드한 원본 PDF
- `vector_db/`: PDF와 Card에서 파생된 Vector 데이터
- `questions/`: 생성된 질문
- `teacher_responses/`: Teacher 원본 응답
- `seeds/`: 검증된 Seed
- `concept_cards/`: 생성된 지식 Card
- `.venv/`: 로컬 Python 환경

Repository를 내려받은 사용자는 자신의 API Key와 PDF로 데이터를 새로
생성해야 합니다.

## 공통 모듈

- `project_config.py`: 경로, 모델 및 Vector DB 설정
- `pipeline_utils.py`: YAML 파싱, Seed 검증 및 상세 섹션 정의
- `student_client.py`: 로컬 Ollama Student 모델 연결
- `teacher_client.py`: 외부 Teacher API 연결
- `category_manager.py`: Category 추가·삭제와 연관 데이터 정리
- `knowledge_tree.py`: 지식 트리 데이터 및 Graphviz 생성
- `rag_service.py`: Vector 검색 및 Ollama 답변 생성
