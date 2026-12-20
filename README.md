# 3D Pose Keypoints 기반 어깨 운동 동작 인식 프로젝트

# 1. 프로젝트 소개

본 프로젝트는 MediaPipe BlazePose를 통해 추출한 3차원 관절 좌표와 PyTorch 기반의 MLP 모델을 활용하여 다음 네 가지 어깨 운동 동작을 분류하는 것을 목적으로 합니다.

- Arnold Press (아놀드 프레스)
- Front Raise (프론트 레이즈)
- Lateral Raise (사이드 레터럴 레이즈)
- Seated Shoulder Press (시티드 숄더 프레스)

Baseline, Improved, V2, V3 모델을 순차적으로 구현하였으며, 기존 좌표계의 한계점을 개선하기 위해 신체 중심 좌표계(Body-local Coordinate System)를 적용한 최종 P8 모델을 구현하였습니다.

# 2. 실행 환경 및 라이브러리 설치

# 2.1 실행 환경

- Python 3.10
- Anaconda 또는 Miniconda
- PyTorch
- MediaPipe 0.10.21
- OpenCV 4.11.0.86
- NumPy 1.26.4 (권장)
- Pandas, Matplotlib, scikit-learn, Viser

# 2.2 프로젝트 다운로드 및 환경 설정

다음 명령어를 순서대로 실행합니다.

```bash
git clone https://github.com/juyong04/AI_ML_FinalProject_shinjuyong.git
cd AI_ML_FinalProject_shinjuyong
```

이후 모든 명령어는 environment.yml 파일이 위치한 프로젝트 폴더에서 실행합니다.

```bash
conda env create -f environment.yml
conda activate ai_ml_final
python -m pip install numpy==1.26.4 scikit-learn
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

다음 명령어를 통해 Python 버전 및 라이브러리 의존성을 확인합니다.

```bash
python --version
python -m pip check
```

# 3. 데이터 전처리 및 모델 학습 (Training)

본 프로젝트는 총 24개의 운동 영상을 활용하였으며, 학습 데이터 16개, 검증 데이터 4개, 독립 테스트 데이터 4개로 구성하였습니다.

원본 운동 영상은 업로드 제한으로 인해 저장소에 포함하지 않았으며, 사전에 추출한 3차원 관절 좌표와 전처리된 데이터셋을 제공합니다.

# 3.1 데이터셋 생성

모델별 데이터셋을 생성하려는 경우 다음 명령어를 실행합니다.

```bash
python scripts/p2_create_dataset_baseline.py
python scripts/p2_create_dataset_improved.py
python scripts/p2_create_dataset_v2.py
python scripts/p2_create_dataset_v3.py
python scripts/p8_create_dataset_body_local.py
```

# 3.2 모델 학습

각 모델의 학습 명령어는 다음과 같습니다.

```bash
python scripts/p3_train_mlp_baseline.py
python scripts/p3_train_mlp_improved.py
python scripts/p3_train_mlp_v2.py
python scripts/p3_train_mlp_v3.py
python scripts/p3_train_mlp_v4_body_local.py
```

학습된 모델 가중치와 학습 기록은 checkpoints 폴더에 저장됩니다.

기존 데이터셋과 학습된 모델 가중치가 저장소에 포함되어 있으므로, 성능 평가 및 데모 실행만 진행하는 경우 데이터셋 생성과 모델 학습 과정을 생략할 수 있습니다.

# 3.3 모델 성능 평가

기존 모델의 독립 테스트 성능 비교와 V3 및 P8 모델의 성능 비교는 다음 명령어를 통해 진행합니다.

```bash
python scripts/p4_compare_models_with_v3.py
python scripts/p8_compare_independent_test_v3.py
```

성능 평가 결과는 results 폴더에서 확인할 수 있습니다.

# 4. 데모 실행 방법 (Demo)

학습된 최종 P8 모델을 활용하여 운동 동영상의 동작을 분류하는 데모 프로그램을 구현하였습니다.

다음 명령어를 실행하여 데모 프로그램을 실행합니다.

```bash
conda activate ai_ml_final
python -u -c "import runpy; runpy.run_path(r'demo/demo_app.py', run_name='__main__')"
```

동영상 선택 창에서 운동 영상을 선택하면 관절 좌표 추출, 운동 동작 분류 및 시각화가 진행됩니다.

원본 운동 영상은 저장소에 포함되어 있지 않으므로 실제 운동 동작 분류 및 시각화 기능을 확인하기 위해서는 별도의 운동 동영상을 준비해야 합니다.

# 5. 성능 평가 결과 (Results Summary)

# 5.1 검증 데이터 성능 비교

| 모델 | 프레임당 특징 수 | 검증 정확도 |
|---|---:|---:|
| Baseline | 99 | 63.79% |
| Improved | 202 | 63.79% |
| V2 | 214 | 67.24% |
| V3 | 32 | 77.59% |
| P8 (Final) | 32 | 90.52% |

# 5.2 독립 테스트 성능 비교

보고서에 기록된 독립 테스트 결과는 다음과 같습니다.

| 모델 | 정답 수 | 정확도 |
|---|---:|---:|
| V3 | 2 / 4 | 50.00% |
| P8 (Final) | 4 / 4 | 100.00% |

최종 P8 모델은 기존 V3 모델 대비 검증 정확도가 12.93%p 향상되었으며, 독립 테스트에서도 개선된 분류 성능을 보였습니다.

다만 독립 테스트 데이터의 수가 제한적이므로 모델의 일반화 성능을 검증하기 위해서는 추가적인 데이터 수집 및 평가가 필요합니다.

실행 환경 및 라이브러리 버전에 따라 재학습 결과에 일부 차이가 발생할 수 있습니다.
