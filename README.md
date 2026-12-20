# 3D Pose Keypoints 기반 어깨 운동 동작 인식 프로젝트

## 1. 프로젝트 소개

본 프로젝트는 MediaPipe를 통해 추출한 3차원 관절 좌표와 PyTorch 기반의 MLP(Multi-Layer Perceptron) 모델을 활용하여 어깨 운동 동작을 분류하는 것을 목적으로 합니다.

분류 대상 운동은 다음과 같습니다.

- Arnold Press (아놀드 프레스)
- Front Raise (프론트 레이즈)
- Lateral Raise (사이드 레터럴 레이즈)
- Seated Shoulder Press (시티드 숄더 프레스)

기존 Baseline V3 모델의 한계점을 개선하기 위해 신체 중심의 상대적인 좌표계(Body-local Coordinate System)를 적용한 P8 모델을 구현하였으며, 검증 데이터와 독립 테스트 데이터를 활용하여 두 모델의 성능을 비교하였습니다.

## 2. 실행 환경 및 라이브러리 설치

### 2.1 개발 환경

본 프로젝트는 다음과 같은 환경을 기반으로 개발하였습니다.

- Python 3.10
- Anaconda 또는 Miniconda
- PyTorch
- MediaPipe
- OpenCV
- NumPy
- scikit-learn
- Viser
- Tkinter

GPU가 없는 환경에서도 CPU 기반으로 모델 학습 및 추론을 진행할 수 있도록 구성하였습니다.

### 2.2 사전 설치 프로그램

새로운 컴퓨터에서 프로젝트를 실행하기 위해서는 Git과 Anaconda 또는 Miniconda가 설치되어 있어야 합니다.

- Git: https://git-scm.com/downloads
- Miniconda: https://docs.anaconda.com/miniconda/

설치가 완료되면 Anaconda Prompt 또는 Conda 명령어를 사용할 수 있는 터미널에서 아래의 명령어를 순서대로 실행해 주시기 바랍니다.

### 2.3 GitHub 저장소 다운로드

다음 명령어를 실행하여 GitHub 저장소를 다운로드하고 프로젝트 폴더로 이동합니다.

```bash
git clone https://github.com/juyong04/AI_ML_FinalProject_shinjuyong.git
cd AI_ML_FinalProject_shinjuyong
```

이후 모든 명령어는 프로젝트의 최상위 폴더에서 실행해 주시기 바랍니다.

### 2.4 가상환경 생성 및 활성화

프로젝트 실행에 필요한 기본 라이브러리 및 의존성은 `environment.yml` 파일에 정의되어 있습니다.

다음 명령어를 실행하여 프로젝트 전용 가상환경을 생성합니다.

```bash
conda env create -f environment.yml
```

가상환경 생성이 완료되면 다음 명령어를 통해 해당 환경을 활성화합니다.

```bash
conda activate ai_ml_final
```

### 2.5 추가 라이브러리 설치

모델 학습 및 성능 평가에 필요한 추가 라이브러리를 설치합니다.

```bash
python -m pip install "numpy<2" scikit-learn
```

GPU가 없는 컴퓨터에서도 프로젝트를 실행할 수 있도록 CPU용 PyTorch를 설치합니다.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2.6 실행 환경 확인

다음 명령어를 통해 Python 버전을 확인합니다.

```bash
python --version
```

Python 3.10 버전이 출력되는지 확인해 주시기 바랍니다.

이후 주요 라이브러리가 정상적으로 설치되었는지 확인하기 위해 다음 명령어를 실행합니다.

```bash
python -c "import torch, mediapipe, cv2, numpy, sklearn, viser, tkinter; print('Installation OK')"
```

라이브러리 간 의존성 충돌 여부는 다음 명령어를 통해 확인할 수 있습니다.

```bash
python -m pip check
```

오류가 발생하지 않는 경우 이후 데이터 전처리 및 모델 학습 과정을 진행합니다.

## 3. 데이터셋 구성

본 프로젝트에서는 총 24개의 어깨 운동 영상을 활용하여 데이터셋을 구성하였습니다.

| 데이터 구분 | 영상 개수 |
|---|---:|
| 학습 데이터(Training) | 16개 |
| 검증 데이터(Validation) | 4개 |
| 독립 테스트 데이터(Independent Test) | 4개 |
| 합계 | 24개 |

각 운동 영상에서 MediaPipe를 활용하여 3차원 관절 좌표를 추출하였으며, 추출된 관절 좌표를 기반으로 모델 학습에 필요한 특징 데이터를 생성하였습니다.

개선된 P8 모델은 연속된 30개 프레임에서 프레임당 32개의 특징을 활용하며, 총 960차원의 데이터를 모델의 입력값으로 사용합니다.

### 3.1 원본 영상 미포함 안내

개인정보 보호 및 저장소 용량 관리를 위해 학습 및 테스트에 사용된 원본 운동 영상은 GitHub 저장소에 포함하지 않았습니다.

대신 원본 영상에서 사전에 추출한 Keypoints 데이터를 활용하여 데이터셋 생성, 모델 학습 및 성능 평가를 진행할 수 있도록 구성하였습니다.

따라서 원본 영상 다운로드 및 관절 좌표 추출 과정은 생략하고, 저장소에 포함된 Keypoints 데이터를 기반으로 이후 과정을 진행합니다.

## 4. 데이터 전처리 및 데이터셋 생성

기존에 추출된 관절 좌표 데이터를 활용하여 P8 모델의 학습 및 검증 데이터셋을 생성합니다.

다음 명령어를 실행해 주시기 바랍니다.

```bash
python scripts/p8_create_dataset_body_local.py
```

해당 코드는 다음과 같은 작업을 수행합니다.

- 기존에 추출된 Keypoints 데이터 불러오기
- 학습 및 검증 데이터 구분
- 신체 중심의 상대적인 좌표계 변환
- 관절 각도 및 좌표 변화량 계산
- 30프레임 단위의 시퀀스 데이터 생성
- 모델 학습용 및 검증용 데이터셋 저장

입력 데이터 경로는 다음과 같습니다.

```text
data/raw_keypoints/
data/fixed_split.json
```

생성된 데이터셋은 다음 경로에 저장됩니다.

```text
data/dataset_v4_body_local/
```

데이터셋 생성이 완료되면 모델 학습을 진행할 수 있습니다.

## 5. 모델 학습 방법 (Training)

데이터셋 생성이 완료된 이후 다음 명령어를 실행하여 P8 모델의 학습을 진행합니다.

```bash
python scripts/p3_train_mlp_v4_body_local.py
```

본 프로젝트에서 활용한 MLP 모델의 구조는 다음과 같습니다.

| 계층 | 노드 수 |
|---|---:|
| 입력층(Input Layer) | 960 |
| 은닉층 1(Hidden Layer 1) | 128 |
| 은닉층 2(Hidden Layer 2) | 64 |
| 출력층(Output Layer) | 4 |

모델 학습 과정에서는 학습 데이터와 검증 데이터를 활용하며, 검증 정확도가 가장 높은 모델의 가중치를 저장하도록 구성하였습니다.

학습이 완료되면 다음 경로에 모델 체크포인트가 생성됩니다.

```text
checkpoints/best_mlp_v4_body_local.pth
```

모델 학습 기록, 혼동행렬(Confusion Matrix) 및 검증 데이터 예측 결과는 `results` 폴더에 저장됩니다.

## 6. 독립 테스트 및 모델 성능 비교

기존 Baseline V3 모델과 개선된 P8 모델의 성능을 비교하기 위해 다음 명령어를 실행합니다.

```bash
python scripts/p8_compare_independent_test_v3.py
```

해당 코드는 학습 및 검증 과정에 사용되지 않은 독립 테스트 데이터를 활용하여 두 모델의 운동 동작 분류 성능을 비교합니다.

원본 영상 없이 성능 비교를 실행하기 위해서는 독립 테스트 코드에서 요구하는 Keypoints 데이터와 Baseline V3 및 P8 모델의 체크포인트 파일이 필요합니다.

필요한 데이터와 체크포인트 파일이 준비되어 있는 경우 각 모델의 운동 동작 분류 결과 및 정확도를 확인할 수 있습니다.

## 7. 데모 실행 방법 (Demo)

학습된 P8 모델을 활용하여 운동 동영상의 동작을 분류하는 데모 프로그램을 구현하였습니다.

프로젝트 최상위 폴더에서 다음 명령어를 실행해 주시기 바랍니다.

```bash
python -m scripts.demo_app
```

데모 프로그램의 주요 실행 과정은 다음과 같습니다.

1. 학습된 P8 모델의 체크포인트 불러오기
2. 운동 동영상 선택 인터페이스 실행
3. MediaPipe를 활용한 관절 좌표 추출
4. Body-local 기반 특징 데이터 생성
5. 학습된 MLP 모델을 활용한 운동 동작 분류
6. 운동 동작 분류 결과 및 관절 좌표 시각화

### 7.1 데모 실행 및 검증 시 참고 사항

개인정보 보호를 위해 프로젝트 개발 및 성능 평가에 사용된 원본 운동 동영상은 GitHub 저장소에 포함하지 않았습니다.

이에 따라 저장소에 포함된 파일만으로는 기존 운동 영상을 활용한 전체 데모 실행 결과를 재현하기 어렵다는 점을 참고해 주시기 바랍니다.

다만 필요한 실행 환경과 체크포인트가 준비된 경우 데모 프로그램 실행 및 디버깅을 통해 다음 항목을 확인하실 수 있습니다.

- 데모 프로그램의 초기 실행 여부
- 학습된 모델 체크포인트의 정상적인 로드 여부
- 동영상 선택 인터페이스의 실행 여부
- 디버깅을 통한 프로그램 실행 흐름 및 코드 구조
- 운동 동작 분류 및 시각화 기능의 구현 방식

실제 운동 동작 분류 및 시각화 기능을 확인하고자 하시는 경우 별도의 운동 동영상을 준비하신 후 동영상 선택 창에서 해당 파일을 선택해 주시기 바랍니다.

지원하는 동영상 파일 형식은 MP4, AVI, MOV, MKV입니다.

## 8. 모델 학습 및 성능 평가 결과 (Results Summary)

### 8.1 검증 데이터 성능 비교

| 모델 | 정답 수 | 정확도 |
|---|---:|---:|
| Baseline V3 | 90 / 116 | 77.59% |
| 개선 모델 P8 | 105 / 116 | 90.52% |

개선된 P8 모델은 기존 Baseline V3 모델과 비교하여 검증 데이터에서 약 12.93%p의 정확도 향상을 보였습니다.

### 8.2 독립 테스트 데이터 성능 비교

| 모델 | 정답 수 | 정확도 |
|---|---:|---:|
| Baseline V3 | 2 / 4 | 50.00% |
| 개선 모델 P8 | 4 / 4 | 100.00% |

기존 Baseline V3 모델은 총 4개의 독립 테스트 데이터 중 2개의 운동 동작을 정확하게 분류하였습니다.

반면 개선된 P8 모델은 총 4개의 독립 테스트 데이터에 대해 모두 정확한 분류 결과를 보였습니다.

이를 통해 신체 중심의 상대적인 좌표계를 활용한 P8 모델이 기존 모델보다 개선된 운동 동작 분류 성능을 보였음을 확인하였습니다.

다만 독립 테스트 데이터의 수가 제한적이므로 모델의 일반화 성능을 검증하기 위해서는 추가적인 데이터 수집 및 평가가 필요합니다.

또한 실행 환경, 라이브러리 버전 및 연산 장치 등에 따라 재학습 결과에 일부 차이가 발생할 수 있습니다.

## 9. 전체 실행 명령어 요약

프로젝트 다운로드부터 실행 환경 설정, 데이터 전처리, 모델 학습, 성능 평가 및 데모 실행까지의 전체 명령어를 다음과 같이 정리하였습니다.

### 9.1 프로젝트 다운로드 및 실행 환경 설정

```bash
git clone https://github.com/juyong04/AI_ML_FinalProject_shinjuyong.git

cd AI_ML_FinalProject_shinjuyong

conda env create -f environment.yml

conda activate ai_ml_final

python -m pip install "numpy<2" scikit-learn

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

python --version

python -m pip check
```

### 9.2 데이터셋 생성 및 모델 학습

```bash
python scripts/p8_create_dataset_body_local.py

python scripts/p3_train_mlp_v4_body_local.py
```

### 9.3 독립 테스트 및 성능 평가

```bash
python scripts/p8_compare_independent_test_v3.py
```

### 9.4 데모 프로그램 실행

```bash
python -m scripts.demo_app
```

원본 운동 영상은 저장소에 포함되어 있지 않으므로 데모 프로그램의 초기 실행, 모델 로드, 동영상 선택 인터페이스 및 디버깅을 중심으로 확인해 주시기 바랍니다.

전체 운동 동작 분류 및 시각화 기능을 실행하기 위해서는 별도의 운동 동영상이 필요합니다.

## 10. 프로젝트 결론

본 프로젝트에서는 MediaPipe를 활용한 3차원 관절 좌표 추출과 PyTorch 기반의 MLP 모델을 활용하여 어깨 운동 동작 분류 시스템을 구현하였습니다.

기존 카메라 좌표계 기반 특징 데이터의 한계점을 개선하기 위해 신체 중심의 상대적인 좌표계를 적용하였습니다.

실험 결과, 개선된 P8 모델이 기존 Baseline V3 모델보다 검증 데이터 및 독립 테스트 데이터에서 향상된 분류 정확도를 보였음을 확인하였습니다.

이를 통해 신체 중심의 상대적인 특징 데이터를 활용한 운동 동작 인식 방식의 가능성을 확인하였습니다.
