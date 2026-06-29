# CarRacing-v3 PPO Reinforcement Learning

Bu repo, Gymnasium `CarRacing-v3` ortaminda PPO ajaninin episode bazli egitimi,
checkpoint secimi, deterministic evaluation, random policy baseline karsilastirmasi
ve hiperparametre duyarliligi deneylerini icerir.

Ana calistirma ve Colab notlari `kod/README.md` dosyasindadir.

## Proje Yapisi

* `kod/`: egitim, evaluation, baseline, sensitivity ve grafik scriptleri
* `sonuclar/`: CSV sonuc dosyalari ve ham episode loglari
* `sunum/grafikler/`: uretilen PNG grafikler ve grafik yorumlari
* `rapor/`: rapor dosyalari icin ayrilan klasor
* `colab_runner.ipynb`: Google Colab uzerinden scriptleri calistiran runner

Buyuk model agirliklari, checkpoint dosyalari, sanal ortamlar ve gecici dosyalar
GitHub reposuna eklenmez.
