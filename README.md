# TBCT Submission Guide

이 저장소는 TBCT 4-class multi-label 분류 과제 제출용 코드 저장소입니다.

예측 대상 클래스는 다음 4개입니다.

- `Rt temporal`
- `Lt temporal`
- `Rt otitis`
- `Lt otitis`

현재 제출 모델은 단일 모델이 아니라 `3-model class-wise ensemble`이 패키징된 `best_model.pth`를 사용합니다.

검증 기준 최고 결과는 다음과 같습니다.

- `Accuracy = 85.33%`
- `Macro F1 = 0.8452`
- `Rt otitis F1 = 0.4167`

## 1. GitHub 저장소에 없는 파일

GitHub에는 용량 문제 때문에 아래 2개 파일을 포함하지 않았습니다.

- `best_model.pth`
- `conda_env_tbct_rad.yml`

아래 Google Drive에서 다운로드한 뒤, 이 저장소 루트에 넣어서 사용하면 됩니다.

- Google Drive: <https://drive.google.com/drive/folders/1oQR1n9figa-3RBsPMPcJvYtpebcPFqfQ?usp=sharing>

최종 폴더 구조는 아래와 같아야 합니다.

```text
submissions_2020741029/
├── README.md
├── model.py
├── inference.py
├── submission_validation.csv
├── conda_list_tbct_rad.txt
├── runtime_versions.txt
├── best_model.pth
└── conda_env_tbct_rad.yml
```

다운로드 후 확인:

```bash
cd /path/to/submissions_2020741029
ls
```

`best_model.pth`와 `conda_env_tbct_rad.yml`가 보여야 합니다.

## 2. 저장소 파일 설명

- `model.py`
  제출 모델 정의 파일입니다.
- `inference.py`
  제출용 추론 스크립트입니다.
- `best_model.pth`
  실제 제출에 사용하는 체크포인트입니다.
- `submission_validation.csv`
  현재 최고 성능 기준의 validation 예측 CSV입니다.
- `conda_env_tbct_rad.yml`
  제출/추론 재현용 conda 환경 파일입니다.
- `conda_list_tbct_rad.txt`
  원본 로컬 환경 참고용 패키지 목록입니다.
- `runtime_versions.txt`
  원본 환경과 portable 환경 기준 버전 메모입니다.

## 3. 사전 준비

아래 2개 경로를 먼저 준비합니다.

- `REPO_ROOT`
  이 저장소가 위치한 경로
- `DATA_ROOT`
  CT PNG 데이터가 들어 있는 루트 경로

validation 평가까지 하려면 아래도 필요합니다.

- `TEMPLATE_CSV`
  validation 또는 test용 submission template CSV 경로
- `EVAL_SCRIPT`
  `evaluation.py` 경로
- `VAL_ANSWER_CSV`
  validation 정답 CSV 경로

예시:

```bash
export REPO_ROOT="/path/to/submissions_2020741029"
export DATA_ROOT="/path/to/data"
export TEMPLATE_CSV="/path/to/submission_template.csv"
export EVAL_SCRIPT="/path/to/evaluation.py"
export VAL_ANSWER_CSV="/path/to/val_set.csv"
```

## 4. conda 테스트 환경 생성 방법

아래 과정은 "새 테스트 환경을 만들고, 그 환경에서 실제로 추론이 도는지 확인"하는 기준입니다.

```bash
cd "$REPO_ROOT"
conda env remove -n tbct_rad_test_submit -y
conda env create -n tbct_rad_test_submit -f conda_env_tbct_rad.yml
```

활성화:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tbct_rad_test_submit
```

설치 확인:

```bash
python -V
python -c "import torch, torchvision, numpy, pandas, sklearn, PIL, tqdm; print(torch.__version__, torchvision.__version__)"
```

## 5. 가장 간단한 inference 테스트

다른 사용자 기준의 가장 간단한 smoke test는 validation template를 이용해 CSV가 정상 생성되는지만 보는 것입니다.

```bash
cd "$REPO_ROOT"

python inference.py \
  --model_path best_model.pth \
  --data_root "$DATA_ROOT" \
  --template_csv "$TEMPLATE_CSV" \
  --output_csv submission_validation_testenv.csv \
  --split_hint val
```

정상 실행되면 `submission_validation_testenv.csv`가 생성됩니다.

## 6. validation 평가 방법

정답이 있는 validation set에서는 아래처럼 평가할 수 있습니다.

```bash
python "$EVAL_SCRIPT" \
  --answer_csv "$VAL_ANSWER_CSV" \
  --pred_csv "$REPO_ROOT/submission_validation_testenv.csv"
```

즉, validation 확인 전체 순서는 아래 4단계입니다.

1. `conda env create -n tbct_rad_test_submit -f conda_env_tbct_rad.yml`
2. `conda activate tbct_rad_test_submit`
3. `python inference.py ... --output_csv submission_validation_testenv.csv`
4. `python evaluation.py --answer_csv ... --pred_csv ...`

## 7. test 데이터 추론 방법

test set은 정답 CSV가 없으므로, 평가가 아니라 제출용 예측 CSV 생성만 진행합니다.

test용 template CSV 경로를 지정한 뒤 아래처럼 실행합니다.

```bash
export TEST_TEMPLATE_CSV="/path/to/test_submission_template.csv"

cd "$REPO_ROOT"

python inference.py \
  --model_path best_model.pth \
  --data_root "$DATA_ROOT" \
  --template_csv "$TEST_TEMPLATE_CSV" \
  --output_csv submission_test.csv \
  --split_hint test
```

실행 후 생성되는 `submission_test.csv`를 제출용으로 사용하면 됩니다.

## 8. hidden_test 데이터 추론 방법

hidden test도 방식은 동일하고 `split_hint`만 바꾸면 됩니다.

```bash
export HIDDEN_TEMPLATE_CSV="/path/to/hidden_test_submission_template.csv"

cd "$REPO_ROOT"

python inference.py \
  --model_path best_model.pth \
  --data_root "$DATA_ROOT" \
  --template_csv "$HIDDEN_TEMPLATE_CSV" \
  --output_csv submission_hidden_test.csv \
  --split_hint hidden_test
```

hidden test는 정답이 없으므로 로컬에서는 CSV 생성까지만 확인 가능합니다.

## 9. CPU에서 테스트하는 방법

GPU가 없거나 CUDA를 쓰지 않을 경우에는 `--cpu` 옵션을 추가하면 됩니다.

```bash
cd "$REPO_ROOT"

python inference.py \
  --model_path best_model.pth \
  --data_root "$DATA_ROOT" \
  --template_csv "$TEMPLATE_CSV" \
  --output_csv submission_validation_cpu.csv \
  --split_hint val \
  --cpu
```

## 10. 실행 시 주의 사항

- `best_model.pth`는 패키지형 앙상블 체크포인트입니다.
- 따라서 별도로 `stack_slices`, `head_type`, `backbone_name` 등을 다시 줄 필요가 없습니다.
- `inference.py`가 체크포인트 내부 설정을 읽어 자동으로 필요한 추론 설정을 맞춥니다.
- `best_model.pth` 또는 `conda_env_tbct_rad.yml`가 없으면 GitHub 저장소만으로는 완전한 재현이 되지 않습니다.
- 반드시 두 파일을 내려받아 저장소 루트에 둔 뒤 실행해야 합니다.
- `TEMPLATE_CSV`는 validation/test/hidden_test 중 현재 실행 목적에 맞는 CSV로 지정해야 합니다.
