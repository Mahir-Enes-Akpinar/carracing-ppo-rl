# Degisiklik Listesi

* PPO egitimi episode bazli loglanacak sekilde duzenlendi.
* 200.000 timestep yerine 1000 episode tabanli ana egitim plani eklendi.
* Random policy baseline eklendi.
* Gamma ve clip_range icin hiperparametre duyarliligi eklendi.
* Grafikler episode return uzerinden yeniden uretilecek sekilde duzenlendi.
* Ham episode log CSV dosyalari eklendi.
* `np.random.seed()` kullanimi kaldirildi ve `numpy.random.default_rng` kullanimina gecildi.
* Teslim klasor yapisi hocanin istedigi formata gore duzenlendi.
* Karsilastirma algoritmasina ait egitim, evaluation ve grafik akislari teslim kodundan cikarildi; proje PPO-only hale getirildi.
