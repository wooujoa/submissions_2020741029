# Submission Setup And Test Guide

## 1. 현재 제출 폴더 상태

- core 제출 파일
  - `model.py`
  - `inference.py`
  - `best_model.pth`
  - `submission_validation.csv`
- 환경 파일
  - `conda_env_tbct_rad.yml`
- 참고 파일
  - `conda_list_tbct_rad.txt`
  - `runtime_versions.txt`

검증 결과 기준 최고 제출 후보 성능은 다음과 같습니다.

- `Accuracy = 85.33%`
- `Macro F1 = 0.8452`
- `Rt otitis F1 = 0.4167`

이 폴더의 `best_model.pth`는 단일 모델이 아니라 `3-model class-wise ensemble` 패키지입니다.

## 2. 환경 파일 역할

`conda_env_tbct_rad.yml`은 제출 및 추론 재현용 `portable env`입니다.

- 목적: 다른 환경에서도 `inference.py`와 `evaluation.py`가 다시 실행되도록 구성
- 포함: 실제 추론/평가에 필요한 최소 패키지
- 제외: 원본 학습 환경에만 있던 CUDA wheel, `radimagenet-models`, 불필요한 training 부가 패키지

반면 `conda_list_tbct_rad.txt`와 `runtime_versions.txt`는 현재 로컬 `tbct_rad` 환경의 참고 기록입니다.
즉, 이 둘은 스냅샷용이고, 실제 재생성은 `conda_env_tbct_rad.yml` 기준으로 하는 것이 권장됩니다.

## 3. 테스트 환경 생성 및 확인

아래 순서로 새 conda 테스트 환경을 만든 뒤, 해당 환경에서 추론과 평가가 동작하는지 확인할 수 있습니다.

```bash
cd /home/jwg/Desktop/DL\ Project/submissions_2020741029

conda env remove -n tbct_rad_test_submit -y
conda env create -n tbct_rad_test_submit -f conda_env_tbct_rad.yml
conda activate tbct_rad_test_submit
```

설치 확인:

```bash
python -V
python -c "import torch, torchvision, numpy, pandas, sklearn, PIL, tqdm; print(torch.__version__, torchvision.__version__)"
```

위 절차는 로컬에서 새 테스트 환경을 만들어 실행하는 기준으로 정리되어 있습니다.

## 4. 검증 데이터 추론

새로 만든 테스트 환경이 활성화된 상태에서 아래 명령어를 실행합니다.

```bash
cd /home/jwg/Desktop/DL\ Project/submissions_2020741029

python inference.py \
  --model_path best_model.pth \
  --data_root ../data \
  --template_csv ../submissions/submission_template.csv \
  --output_csv submission_validation.csv
```

검증 결과 채점:

```bash
cd /home/jwg/Desktop/DL\ Project/submissions

python evaluation.py \
  --answer_csv val_set.csv \
  --pred_csv ../submissions_2020741029/submission_validation.csv
```

즉, 실제 로컬 검증 순서는 다음과 같습니다.

1. `conda env create -n tbct_rad_test_submit -f conda_env_tbct_rad.yml`
2. `conda activate tbct_rad_test_submit`
3. `python inference.py ...`
4. `python evaluation.py ...`

## 5. test 데이터 적용 방법

로컬에 test용 template CSV가 있을 때는 `template_csv`만 바꿔서 사용하면 됩니다.

```bash
cd /home/jwg/Desktop/DL\ Project/submissions_2020741029

python inference.py \
  --model_path best_model.pth \
  --data_root ../data \
  --template_csv /path/to/test_submission_template.csv \
  --output_csv submission_test.csv \
  --split_hint test
```

## 6. hidden_test 데이터 적용 방법

채점 서버 또는 로컬 hidden test 구조에서 `split_hint`만 `hidden_test`로 바꾸면 됩니다.

```bash
cd /home/jwg/Desktop/DL\ Project/submissions_2020741029

python inference.py \
  --model_path best_model.pth \
  --data_root ../data \
  --template_csv /path/to/hidden_test_submission_template.csv \
  --output_csv submission_hidden_test.csv \
  --split_hint hidden_test
```

## 7. 주의 사항

- `best_model.pth`는 패키지형 앙상블 체크포인트이므로, `inference.py`가 내부 설정을 자동으로 읽습니다.
- 따라서 별도로 `stack_slices`, `head_type`, `backbone_name` 등을 다시 줄 필요가 없습니다.
- `data_root`는 실제 데이터 폴더를 가리켜야 합니다.
- 로컬에서는 hidden test 정답이 없으므로 CSV 생성까지만 확인 가능합니다.
