# CarRacing-v3 PPO Projesi

Bu klasor Gymnasium `CarRacing-v3` ortaminda PPO algoritmasini episode return uzerinden egitmek, test etmek ve raporlamak icin hazirlanmistir. Kodlar Colab uyumlu `.py` dosyalari olarak tutulur; notebook yalnizca bu dosyalari sirayla calistiran runner gorevi gorur.

## Ortam

* Ortam: `CarRacing-v3`
* State space: `Box(0, 255, (96, 96, 3), uint8)`
* Action space: `Box([-1, 0, 0], 1.0, (3,), float32)`
* Action anlami: `[steering, gas, brake]`
* API: sadece `gymnasium` kullanilir.

## Reward Fonksiyonu

Kod reward fonksiyonunu degistirmez; Gymnasium CarRacing-v3 ortamindaki kendi odul yapisi kullanilir. Her frame icin `-0.1` ceza vardir. Ziyaret edilen her yeni pist tile'i icin `1000/N` odul verilir; `N` pistteki toplam tile sayisidir. Pist tamamlanirsa tile odulu yaklasik `1000` olur.

LaTeX ifade:

```text
R = \sum_{i \in \text{visited tiles}} \frac{1000}{N} - 0.1F
```

Burada `N` toplam track tile sayisi, `F` episode boyunca gecen frame sayisidir. Ornek olarak 732 frame'de bitirme durumunda `reward = 1000 - 0.1 * 732 = 926.8`.

## Neden RL?

CarRacing-v3'te eylemler aracin sonraki konumunu, hizini ve pist uzerindeki durumunu etkiler; bu nedenle problem ardilsaldir. Odul gecikmelidir cunku dogru gaz/fren/direksiyon kararlarinin etkisi sonraki frame'lerde ve pist tamamlama basarisinda ortaya cikar. Dinamikler ve goruntu tabanli durum uzayi buyuktur; kucuk deterministik izgara problemlerindeki gibi BFS, A* veya klasik DP ile ucuz ve tam cozum beklenmez. Bu nedenle model-free RL kullanmak uygundur.

## PPO

PPO on-policy bir yontemdir; politika guncellemeleri mevcut politikanin topladigi rollout verisiyle yapilir ve `clip_range` buyuk politika sicramalarini sinirlar. CarRacing-v3 surekli aksiyon uzayina sahip oldugu icin Stable-Baselines3 `CnnPolicy` ile goruntu tabanli PPO egitimi kullanilir.

## Stokastiklik, Markov ve POMDP

Track uretimi seed ile kontrol edilebilir olsa da farkli track seed'leri farkli pist geometrileri uretir; deneyler bu nedenle coklu seed ile raporlanir. Tam simulator durumu Markov kabul edilebilir, fakat ajan yalnizca `96x96x3` RGB gozlem alir. Hizin ve bazi dinamik degiskenlerin tek kareden eksik anlasilabilmesi nedeniyle pratikte kismi gozlemlenebilirlik tartismasi vardir. Rapor bu ayrimi CarRacing-v3 gozlemleri uzerinden aciklamalidir.

## Deney Plani

Ana egitimde PPO seed listesindeki degerlerle 1000 episode'a kadar egitilir. Stable-Baselines3 `learn()` timestep aldigi icin `total_timesteps=2000000` ust limit olarak verilir, fakat callback `max_episodes` dolunca egitimi durdurur. Her episode sonunda `sonuclar/loglar/` altina ham CSV log yazilir. Evaluation deterministic/greedy kosuda PPO icin seed basina 100 episode olarak calisir.

Egitim sirasinda her 50 episode'da checkpoint alinmistir. Tum checkpointleri uzun evaluation ile test etmek yerine, once episode return loglarina gore her seed icin en iyi top-k checkpoint adaylari secilir. Bu adaylar kisa deterministic evaluation ile karsilastirilir. En yuksek mean evaluation reward degerine sahip checkpoint final model olarak `models/{algorithm}_carracing_seed_{seed}.zip` yoluna kopyalanir ve mevcut `evaluate.py` bu secilen best modeli degerlendirir.

Random baseline egitilmis model kullanmaz; sadece `env.action_space.sample()` ile 5 seed x 200 episode test edilir.

## Hiperparametre Duyarliligi

Hiperparametre duyarliligi deneyleri ana egitimlerden ayri olarak daha kisa sureli ve tek seed uzerinde yurutulmustur. Amac nihai performansi bu deneylerden belirlemek degil, secilen hiperparametrelerin ajan davranisi uzerindeki etkisini gozlemlemektir. Bu nedenle her deneyde yalnizca bir hiperparametre degistirilmis, diger kritik parametreler ana konfigurasyondaki degerlerinde sabit tutulmustur. PPO icin gamma ve clip_range parametreleri incelenmistir.

Bu yaklasim one-factor-at-a-time sensitivity analysis olarak kullanilir. PPO icin `gamma = 0.85, 0.95, 0.99` denenirken `clip_range=0.2` sabit tutulur; `clip_range = 0.05, 0.2, 0.4` denenirken `gamma=0.99` sabit tutulur. Her sensitivity varyanti `max_episodes=300` ile egitilir ve 50 deterministic evaluation episode ile raporlanir.

## Colab Calistirma

Colab'da `colab_runner.ipynb` dosyasini acin. Notebook su mantikla calisir:

```python
from google.colab import drive
drive.mount('/content/drive')
PROJECT_DIR = "/content/drive/MyDrive/carracing_rl_project"
```

Paket kurulumu:

```bash
apt-get update -qq
apt-get install -y swig xvfb ffmpeg
pip uninstall -y gym stable-baselines3 gymnasium
pip install -U pip
pip install "gymnasium[box2d]==1.2.3" "stable-baselines3[extra]==2.8.0" "pandas==2.2.2" "matplotlib==3.10.0" "pyyaml==6.0.3" "tensorboard==2.20.0"
```

Colab'da `gymnasium==1.3.0` hazir gelirse SB3 cozumleyicisi eski `gym==0.21` surumune geri dusebilir. Bu nedenle notebook once mevcut `gym`, `gymnasium` ve `stable-baselines3` kurulumlarini kaldirir, sonra uyumlu surumleri tek komutta kurar.

Runner komutlari:

```bash
python kod/train.py --algo ppo --config kod/config.yaml --project-dir "$PROJECT_DIR"
python kod/evaluate_checkpoints.py --config kod/config.yaml --project-dir "$PROJECT_DIR" --top-k 3 --eval-episodes 20
python kod/evaluate.py --config kod/config.yaml --project-dir "$PROJECT_DIR"
python kod/baseline_random.py --config kod/config.yaml --project-dir "$PROJECT_DIR"
python kod/run_sensitivity.py --config kod/config.yaml --project-dir "$PROJECT_DIR"
python kod/create_plots.py --config kod/config.yaml --project-dir "$PROJECT_DIR"
```

Tum modeller `PROJECT_DIR/models/`, ham loglar `PROJECT_DIR/sonuclar/loglar/`, sonuc CSV dosyalari `PROJECT_DIR/sonuclar/`, grafikler `PROJECT_DIR/sunum/grafikler/` altina yazilir. Egitim checkpointleri `PROJECT_DIR/models/checkpoints/` altindadir ve kesinti sonrasi script tekrar calistirilinca son checkpointten devam eder.

## Local/Linux Calistirma

```bash
python -m pip install -r kod/requirements.txt
bash kod/run_all.sh
```

## Teslim Zip Hazirlama

Teslim zip'ine kod, config, seeds, README, ham log CSV'leri, sonuc CSV'leri, grafik PNG'leri, rapor, sunum ve `DEGISIKLIK_LISTESI.md` girer. Zip icine `.venv/`, `__pycache__/`, final model `.zip` dosyalari, ara checkpointler ve Colab gecici dosyalari eklenmez.
