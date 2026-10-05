# HemoScan: мега-ресерч — как улучшить проект и что делать дальше

**Дата:** 28 сентября 2026. **Основа:** внутренний аудит проекта (`docs/hemoscan_2_0/MEGA_AUDIT.md`, `context/12-status-and-roadmap.md`, результаты HemoScan 2.0) и внешний поиск: конкуренты, научные работы 2024–2026, датасеты, регуляторика, критерии жюри.

**Как читать.** Пометка **[факт]** — есть ссылка на источник. **[гипотеза]** — мой вывод или оценка, её нужно проверить. Рамка проекта не меняется: исследовательский прототип поддержки решений, диагноз ставит врач.

---

## 0. Коротко: пять главных выводов

1. **Технологически HemoScan уже сильнее обычного студенческого проекта, но слабое место — данные, а не код.** Главные открытые пункты аудита про данные:
   - утечка пациентов между train и test в датасете лейкоза (D01);
   - у модели oval класс совпадает с источником изображений (D02);
   - нет внешней валидации (D04);
   - детектор обучен на маленьком BCCD.

   Пока это не закрыто, любые цифры точности уязвимы для одного вопроса эксперта.
2. **Рынок цифровой морфологии занят дорогими приборами для больших лабораторий.** Там работают CellaVision/Sysmex, Scopio ($125 млн инвестиций, 4 разрешения FDA), SigTuple и Noul. Роботизированные микроскопы стоят от $100 000, а открытый Octopi из Стэнфорда целится в ~$1 000. **Свободная ниша — дешёвое, прозрачное и честное решение для малых и удалённых лабораторий.** Это ровно наша позиция, если её доказать.
3. **Регуляторы везде требуют того же, что уже заложено в HemoScan.** ИИ здесь — предклассификатор, результат проверяет специалист. Наши Evidence Chain, Trust Layer и запрет ИИ отменять Red — не «лишняя осторожность», а соответствие тому, как такие приборы допускают к рынку.
4. **Клинический путь долгий: регистрация, валидация, годы.** Быстрые деньги и данные можно получить через продукты без диагностических заявлений:
   - **обучение морфологии** (HemoScan Academy);
   - **контроль качества мазков** (QC Radar).

   Они же дают размеченные данные для будущей клинической версии.
5. **Для стартап-баттла сильнее всего не новая функция, а доказательство спроса.** Нужно письмо о намерениях или пилот хотя бы с одной лабораторией. Жюри медтех-конкурсов оценивают клиническую потребность, трекшн, рынок, команду и бизнес-модель.

---

## 1. Где проект сейчас — честная оценка

### Сильные стороны [факт — из репозитория]
- 14 зарегистрированных моделей в двух стеках, реестр с SHA-256, детерминированный Consensus Engine.
- Canonical Case Bundle: версии, хэши, аудит, ревью врача.
- Полный веб-продукт: роли, MFA, Panic Room, Active Learning, консилиум на LLM.
- HemoScan 2.0 добавил:
  - Quality Gate — 112 проверок «браузер = сервер»;
  - Precision Engine — 33 эталонных значения;
  - LIVE — медианная ошибка 2,3 % на синтетике;
  - Trust Layer — конформные множества на 8 776 отложенных изображениях.

### Слабые места [факт — из аудита и калибровки]

| Что | Почему это важно | Кто это заметит |
|---|---|---|
| D01: в C-NMC 72 из 73 групп пациентов встречаются в разных split | Точность модели лейкоза завышена. Внешнее исследование подтверждает: случайный split на C-NMC завышает AUROC примерно на 0,04 ([arXiv 2606.24944](https://arxiv.org/abs/2606.24944)) | Любой ML-эксперт в жюри |
| D02: у oval нормальные и положительные примеры из разных источников | F1 = 1,0, скорее всего, отличает источник, а не форму | ML-эксперт |
| Детектор на BCCD | 364 снимка, частые пропущенные рамки эритроцитов, 172 снимка с сильным наложением клеток ([TXL-PBC, Sci Data 2025](https://www.nature.com/articles/s41597-025-05980-z)) | Эксперт по данным |
| Модели лейкоза и анемии слабые | Точность на тесте Keras: 74,2 % и 68,2 %; на уровне 95 % однозначный ответ лишь в 36–38 % случаев (наш Trust Layer) | Врач-гематолог |
| Оптика ESP32-CAM не откалибрована (H01) | Нет измеренной шкалы µm/px, равномерности света, фокуса | Инженер, врач |
| Нет внешней валидации (D04) | Все метрики внутренние | Все |
| Нет клинического партнёра | Этап 10 roadmap «Пилот» не начат | Инвестор, жюри |
| Проект не в отдельном git-репозитории (R03) | Риск потерять работу, нельзя показать историю | Технический член жюри |

**Вывод [гипотеза]:** следующий рывок проекта — **данные, валидация и партнёр**, а не ещё один экран.

---

## 2. Рынок и конкуренты

### 2.1. Кто уже на рынке [факт]

| Компания / продукт | Что делает | Статус и цифры |
|---|---|---|
| **CellaVision** (Sysmex, Beckman) | Цифровая морфология мазка, лидер рынка | Первое разрешение FDA DiffMaster Octavia — K003301, 2001 ([Innolitics 2026](https://innolitics.com/articles/ai-ml-in-digital-pathology-and-the-software-as-an-ivd-paradigm-snapshot/)). Для малых лабораторий есть DC-1 на 10 стёкол в час ([CellaVision](https://www.cellavision.com/products/solutions/solutions-small-labs)). Цены публично не раскрываются |
| **Scopio Labs** | Full-field мазок и костный мозг | FDA K201301 (2020); четвёртое разрешение FDA — июль 2025; сертификация IVDR — февраль 2026; всего $125 млн инвестиций; анализатор CBM в разработке ([MobiHealthNews](https://www.mobihealthnews.com/news/scopio-labs-gains-de-novo-clearance-ai-bone-marrow-analysis-software-and-more-fda-clearances), [Scopio](https://scopiolabs.com/news/scopio-labs-receives-fourth-fda-clearance-elevating-digital-morphology-with-enhanced-ai-powered-rbc-and-platelet-capabilities/), [Tracxn](https://tracxn.com/d/companies/scopio-labs/__M4bVDO2MJZWOd0GQcpNWSugsvkscC7vmSQeg4o6rXeY)) |
| **SigTuple AI100** (Индия) | Автоматический цифровой микроскоп + ИИ | FDA 510(k) в сентябре 2023 — первая индийская компания с таким разрешением; раунд $4 млн в 2024 ([BW Disrupt](https://www.bwdisrupt.com/article/sigtuple-raises-4-mn-in-extended-series-c-round-led-by-sidbi-venture-capital-528696)) |
| **Noul miLab** (Корея) | Картридж: малярия и морфология крови за 15–20 минут | Дистрибуция в Германии и Италии, поставки в Charité. В пилоте BCM выявил все острые лейкозы с бластами в крови (чувствительность 100 %, специфичность 92 %) ([Korea Biomedical Review](https://www.koreabiomed.com/news/articleView.html?idxno=31213), [PR Newswire](https://www.prnewswire.com/news-releases/noul-supplies-ai-diagnostic-platform-milab-to-charite-europes-leading-university-hospital-302595983.html)) |
| **Sight OLO** | ОАК по капле из пальца на картридже | FDA K190898 (2019) ([Innolitics](https://innolitics.com/articles/ai-ml-in-digital-pathology-and-the-software-as-an-ivd-paradigm-snapshot/)) |
| **Vision Hema** (West Medica), **МЕКОС** | Сканеры-анализаторы мазка на рынке РФ | Продаются через российских дистрибьюторов ([ЕСМ](https://eurosmed.ru/products/vision-hema-assist-gematologicheskij-skaner-analizator), [МЕКОС](https://gkvector.com/catalog/opticheskoe-obrudovanie/biologicheskie-mikroskopy/laboratornye-i-medicinskie-mikroskopy/mekos-c2/)) |
| **Octopi** (Стэнфорд, открытый проект) | Автономный микроскоп с ИИ, малярия и другие задачи | Ожидаемая цена ~$1 000 против $100 000+ у роботизированных микроскопов; до 1,5 млн эритроцитов в минуту; питание от батареи или солнца ([Medical Xpress, 2026](https://medicalxpress.com/news/2026-02-microscope-malaria-diagnosis-ai.html)) |
| **Leuko PointCheck** | Нейтропения по видео капилляров ногтевого ложа (ближайший аналог нашего LIVE) | Чувствительность 97 %, специфичность 83 % (AJH, май 2026). Идёт pivotal-исследование на 210 участников, устройство **ещё не одобрено** ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42132420/), [ClinicalTrials](https://clinicaltrials.gov/study/NCT06323447), [Leuko](https://leuko.com/for-clinicians/)) |
| **Sanguina AnemoCheck** | Гемоглобин по фото ногтей | Само приложение **не** разрешено FDA и работает как wellness-продукт; разрешение FDA получил отдельный набор с проколом пальца ([Femtech Insider](https://femtechinsider.com/sanguinas-anemia-screening-app-anemocheck-adds-features-leveraging-new-clinical-study-results/)) |
| **CytoDiffusion** (Кембридж, наука) | Генеративная модель клеток крови | Обучена на >500 000 снимков; точность чуть выше людей; главное — умеет оценивать свою уверенность ([Nature Machine Intelligence / ScienceDaily, 2026](https://www.sciencedaily.com/releases/2026/01/260112214317.htm)) |

### 2.2. Размер рынка
- Оценки аналитических агентств для цифровой морфологии: **$2,1–2,5 млрд в 2025 году, рост около 11 % в год** ([Persistence](https://www.persistencemarketresearch.com/market-research/digital-morphology-analyzers-market.asp), [TBRC/GII](https://www.giiresearch.com/report/tbrc1942720-digital-cell-morphology-system-global-market.html)).
- Рынок гематологических анализаторов: $6,24 млрд в 2025 году ([SNS Insider](https://www.globenewswire.com/news-release/2026/08/28/3352674/0/en/hematology-analyzers-market-size-to-hit-11-63-billion-by-2035-as-ai-enabled-testing-expands-sns-insider.html)).
- **Осторожно:** это платные отчёты агентств, их цифры расходятся. На сцене называйте их как «оценки аналитиков», а не как факт.

### 2.3. Где боль
- **[факт]** Нехватка гематологов и лаборантов особенно остра в странах с низким и средним доходом; специалисты сосредоточены в крупных городах. Телегематология развивается в сельской Индии и Африке ([Frontiers in Public Health, 2026](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2026.1907331/full)).
- **[факт]** FDA разрешает анализаторы цифровой морфологии как **предклассификаторы**, результат обязательно проверяет квалифицированный сотрудник ([PMC обзор](https://pmc.ncbi.nlm.nih.gov/articles/PMC11941716/)).
- **[гипотеза]** Боль малой лаборатории — не «нет ИИ», а три вещи:
  1. нет денег на прибор за десятки тысяч долларов;
  2. нет опытного морфолога рядом;
  3. нет контроля качества мазка и обучения новых сотрудников.

  HemoScan может закрыть все три, но каждую нужно проверить разговорами с лабораториями.

**Вывод по конкурентам [гипотеза]:**
- Прямо конкурировать с CellaVision и Scopio в крупных лабораториях бессмысленно.
- Выигрышная позиция: **«открытый, дешёвый и честный ИИ-ассистент мазка для лабораторий, которые не могут купить CellaVision»** плюс обучение и контроль качества.
- Octopi доказывает, что дешёвая аппаратная часть реальна. Наше отличие — прозрачность: Evidence Chain, два стека, Trust Layer.

---

## 3. Наука и технологии 2024–2026, которые можно взять

### 3.1. Фундаментальная модель для клеток крови [факт]
- **DinoBloom** (MICCAI 2024) — первая фундаментальная модель для гематологии ([arXiv](https://arxiv.org/abs/2404.05022), [GitHub](https://github.com/marrlab/DinoBloom)):
  - построена на DINOv2 и обучена на 13 открытых датасетах, >380 000 изображений лейкоцитов;
  - **лицензия Apache-2.0**;
  - размеры: S — 22 млн, B — 86 млн, L — 304 млн, G — 1,1 млрд параметров;
  - веса лежат на Zenodo.
- **[гипотеза]** DinoBloom-S (22 млн параметров) помещается на GTX 1650 с 4 ГБ. Её можно использовать как общий извлекатель признаков и обучать поверх лёгкие «головы». Это:
  - устойчивее к смене окраски и микроскопа, чем MobileNet с ImageNet;
  - даёт готовые эмбеддинги для поиска похожих клеток и детекции «незнакомых» (OOD).

### 3.2. Данные вместо BCCD и сомнительных split [факт]

| Датасет | Размер | Зачем нам |
|---|---|---|
| **TXL-PBC** (Sci Data 2025) | 1 260 изображений, 18 143 рамки RBC/WBC/Platelets; пересобран из BCCD, BCDD, PBC и Raabin с исправленной разметкой | Замена BCCD для детектора ([Nature](https://www.nature.com/articles/s41597-025-05980-z)) |
| Large-Scale PBC (Sci Data 2026) | 31 489 клеток, 13 классов | Классификация WBC ([Nature](https://www.nature.com/articles/s41597-026-06761-y)) |
| Munich Leukemia Lab (Sci Data 2025) | >40 000 клеток, 18 классов, разметка экспертов | Бласты и патологические клетки ([Nature](https://www.nature.com/articles/s41597-025-06223-x)) |
| AML Matek / PBC Acevedo / Raabin-WBC | 18 365 / 17 092 / 17 965 клеток | Проверка на других датасетах (внешний тест) |
| **WBCBench 2026** (ISBI) | 13 классов, строгое разделение по пациентам, искусственный сдвиг домена: шум, размытие, свет | Честный бенчмарк устойчивости ([arXiv](https://arxiv.org/html/2604.10797v1)) |
| Мультисканерный набор RBC | Сегментация и классификация эритроцитов с разных сканеров | Замена датасетов oval и sickle, где класс совпадает с источником ([arXiv](https://arxiv.org/pdf/2403.18468)) |
| C-NMC с разделением по субъектам | 73 субъекта для обучения, 28 новых для теста | Честная переоценка модели лейкоза: AUROC 0,913 без утечки ([arXiv](https://arxiv.org/abs/2606.24944)) |

**Важно:** у каждого датасета проверить лицензию перед коммерческим использованием.

### 3.3. Неопределённость — тренд, в котором мы уже впереди
- **[факт]** CytoDiffusion (2026) показывает, что главный прорыв — модель, которая «знает, когда не знает».
- **[факт]** Trust Layer HemoScan 2.0 уже делает это математически гарантированно (конформные множества, калибровка ECE) и прямо в интерфейсе врача.
- **[гипотеза]** Развитие:
  - сохранить тестовые вероятности PyTorch-стека и откалибровать его тоже;
  - добавить детекцию незнакомых клеток по эмбеддингам DinoBloom;
  - сделать режим «воздержаться» (abstention): неуверенные клетки идут врачу первыми.

### 3.4. Дешёвое «железо» [факт]
- **Octopi** — открытый автономный сканер (~$1 000) ([Stanford/Medical Xpress](https://medicalxpress.com/news/2026-02-microscope-malaria-diagnosis-ai.html), [bioRxiv](https://www.biorxiv.org/content/10.1101/684423v1)).
- **OpenFlexure** — открытый 3D-печатный микроскоп. На малярии дал 80 % точности оценки паразитемии против 38 % у микроскопистов и сократил время с >100 до <40 минут ([Research Square](https://www.researchsquare.com/article/rs-6809543/v1)).
- **Inkwell** — устройство для автоматического тонкого мазка из деталей меньше чем на $5, без электричества ([arXiv](https://arxiv.org/pdf/2304.10200)). Решает проблему плохих мазков.
- **[гипотеза]** Путь железа HemoScan:
  1. ESP32-CAM для демо;
  2. Raspberry Pi + камера на OpenFlexure-подобной платформе с масляным объективом ×100 и калибровкой предметным микрометром;
  3. моторизованный XY для сканирования полей.

  Изобретать механику с нуля не нужно: берите открытые проекты.

### 3.5. Как правильно валидировать [факт]
- Эталон для лейкоцитарной формулы — **CLSI H20-A2**: ручной подсчёт двумя специалистами по 200 клеток ([CLSI](https://clsi.org/shop/standards/h20/), [ICSH/PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12809377/)).
- **[гипотеза]** Это готовый протокол пилота: N мазков → два морфолога по 200 клеток → сравнение с HemoScan (Бланд–Альтман, согласие по классам, время работы).

---

## 4. Регуляторика: что реально ждёт

| Рынок | Что известно | Что это значит для нас |
|---|---|---|
| **США** [факт] | ИИ для мазка крови рассматривается как IVD по 21 CFR 864, а не как SaMD. Код продукта JOY, предикаты CellaVision K003301 и Scopio K201301 ([Innolitics](https://innolitics.com/articles/ai-ml-in-digital-pathology-and-the-software-as-an-ivd-paradigm-snapshot/)) | Путь 510(k) через предикат теоретически есть, но нужны клинические данные и система качества |
| **ЕС** [факт] | IVDR; требования AI Act к медизделиям высокого риска перенесены на **2 августа 2028** (Digital Omnibus опубликован 24.07.2026) ([Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/), [Morgan Lewis](https://www.morganlewis.com/pubs/2026/06/eu-approves-delays-and-other-amendments-to-certain-eu-ai-act-obligations-what-businesses-should-know)) | Есть время выстроить документацию |
| **Россия** [факт, по данным консультантов — проверить у юриста] | ПО с ИИ относят к 3 классу риска; нужна декларация об ИИ и автоматическая передача данных о работе в систему Росздравнадзора; правила ужесточены с 1 марта 2025 ([certru](https://certru.ru/registracija-po-kak-medicinskogo-izdelija-v-2025-godu-v-rossii/), [Медвестник](https://medvestnik.ru/content/news/Roszdravnadzor-ujestochit-kontrol-za-primeneniem-medicinskogo-iskusstvennogo-intellekta.html)) | Наш Case Bundle и аудит — хорошая основа для такой отчётности |
| **Казахстан** [факт] | Регистрирует НЦЭЛС; для классов 2б и 3 — около 160 календарных дней ([consultants.kz](https://regstandards.kz/service/registracziya-mediczinskih-izdelij-v-kazahstane/), [egov.kz](https://egov.kz/cms/ru/services/2Fpass091_mz)) | Нужен партнёр-регистратор |

**Главный стратегический вывод [гипотеза]:**
- Клиническая регистрация — это годы, клинические данные и система качества (ISO 13485, IEC 62304, ISO 14971).
- Её нельзя сделать до выступления, но можно **начать зарабатывать и собирать данные раньше** на продуктах без диагностических заявлений. Пример — Sanguina: wellness-приложение без FDA и отдельный разрешённый набор.
- **Обязательно:** даже «контроль качества» и «обучение» нужно формулировать так, чтобы они не влияли на диагноз конкретного пациента. Границу проверить с регуляторным консультантом.

---

## 5. Что делать: четыре пути

Оценки 1–10 (больше — лучше) — моя экспертная оценка, **[гипотеза]**.

| Путь | Суть | Скорость до денег | Регуляторный риск | Данные для ИИ | «Вау» для жюри | Что уже есть в коде |
|---|---|---|---|---|---|---|
| **A. HemoScan Academy** | Тренажёр морфологии для студентов-медиков, ординаторов и лаборантов: ИИ показывает клетки, объясняет, проверяет ответы | 9 | 9 (не медизделие при правильной формулировке) | 8 (каждый ответ студента — разметка) | 6 | Карта клеток, Evidence Chain, Active Learning |
| **B. HemoScan QC Radar** | Контроль качества мазков и снимков в лаборатории: резкость, окраска, монослой, дрейф по дням | 7 | 7 | 6 | 5 | Quality Gate, Lab Radar |
| **C. HemoScan Assist** | Предклассификатор и второе мнение для малых лабораторий на дешёвом микроскопе | 3 | 3 (регистрация) | 9 | 8 | Практически всё ядро |
| **D. HemoScan LIVE** | Неинвазивный мониторинг кровотока в капилляре | 1 | 2 | 4 | 10 | LIVE-модуль |

**Факт для D:** ближайший аналог, Leuko PointCheck, после многих лет разработки только в pivotal-исследовании и ещё не одобрен. Это сильный R&D-трек и вау для сцены, но не основной бизнес на ближайший год.

**Обоснование для A [факт]:** рынок обучения реальный. Например, онлайн-платформа самообучения морфологии с ИИ-распознаванием клеток собрала **1 034 пользователя** из разных типов больниц и лабораторий ([BMC Med Educ 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12882271/)). Интерактивные учебные программы по мазку уже изучаются ([BMC Med Educ 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11921644)).

### Рекомендация: «лестница» [гипотеза]

1. **Сейчас:** A + B — деньги, партнёры и размеченные данные без регистрации.
2. **Через 6–12 месяцев:** C — после внешней валидации по CLSI H20-A2 в пилотной лаборатории в режиме silent mode (система работает параллельно и не влияет на решения).
3. **Всегда:** D — как исследовательский трек и главный «вау» на сцене.

Все четыре пути используют одно ядро HemoScan, поэтому код не выбрасывается.

**Бизнес-модель [гипотеза, проверить интервью с лабораториями]:**
- Academy — подписка на студента или вуз, лицензия для учебного центра.
- QC Radar — подписка для лаборатории в месяц.
- Assist — оплата за исследованный мазок плюс комплект оборудования (дешёвый микроскоп + ПО), а не дорогой прибор.
- Первые клиенты: медвузы и колледжи, частные сетевые лаборатории, районные больницы.

---

## 6. План действий

### 6.1. До выступления (осталось около 8 дней)
1. **В `hemoscan-main` не добавлять функций.** По вашему разрешению — только 4 точечных исправления багов (демо-кейс, пустые графики, чёрный квадрат, PNG).
2. **Добавить в речь 2–3 факта** (по одному предложению):
   - «Роботизированные микроскопы стоят $100 000+, а открытые проекты вроде стэнфордского Octopi показывают, что сканер можно сделать за ~$1 000. Мы делаем ИИ-ядро для таких дешёвых микроскопов»;
   - «FDA допускает такие системы только как предклассификатор с проверкой специалистом. HemoScan изначально так устроен: ИИ показывает доказательства, решает врач».
3. **Подготовить ответы на неудобные вопросы** (добавлю в Q&A по вашей просьбе):
   - «Ваши модели обучены на маленьких датасетах?» → «Да, и мы это знаем и измеряем. Следующий шаг — датасеты на 30–40 тыс. клеток, разделение по пациентам и внешний тест».
   - «Чем вы лучше CellaVision?» → «Мы не конкурируем в больших лабораториях. Мы для тех, кто не может купить прибор за десятки тысяч долларов».
   - «Есть ли клиенты?» → лучший ответ — письмо о намерениях (п. 4).
4. **Самое ценное за 8 дней — письмо о намерениях (LOI) от одной лаборатории, кафедры или колледжа.** Например: «готовы протестировать HemoScan на обезличенных мазках» или «готовы использовать тренажёр для студентов». Для жюри это весомее любой новой функции ([критерии медтех-конкурсов](https://dmd.umn.edu/medtechcomp), [HealthTech Investors](https://www.healthtechinvestors.com/pitch-competition)).
5. Отрепетировать демо без интернета: демо-режим, запасное видео, скриншоты на случай сбоя.

### 6.2. Один–три месяца после выступления (HemoScan 2.x)

**Данные и ИИ — главный приоритет**

| # | Задача | Зачем | Сложность |
|---|---|---|---|
| 1 | Переобучить модель лейкоза с разделением C-NMC по субъектам | Закрыть D01, честная метрика | Средняя |
| 2 | Детектор: BCCD → TXL-PBC (+ проверка на BCDD и Raabin) | Точность рамок, меньше пропусков эритроцитов | Средняя |
| 3 | DinoBloom-S как общий извлекатель признаков + лёгкие «головы» для WBC | Устойчивость к окраске и микроскопу | Средняя |
| 4 | Внешний тест: обучение на одном датасете, проверка на другом (PBC → Raabin → Munich) | Первая честная оценка обобщения (частично закрывает D04) | Низкая |
| 5 | Заменить или честно понизить модель oval (D02) | Убрать модель, которая, скорее всего, учит источник | Низкая |
| 6 | Сохранять тестовые вероятности PyTorch и включить Trust Layer для обоих стеков | Полный слой доверия | Низкая |
| 7 | Детекция незнакомых клеток (OOD) по эмбеддингам | «Такую клетку модель не видела» → врач | Средняя |
| 8 | Восстановить воспроизводимость реестра моделей (R01) | Идентичность релиза | Низкая |

**Продукт**
- Прототип HemoScan Academy: режим «угадай клетку». Студент классифицирует клетку, система показывает ответ эксперта, Evidence Chain и множество Trust Layer. Статистика ошибок по типам клеток.
- QC Radar: отчёт по партии мазков — доля отклонённых кадров, резкость, окраска, дрейф по дням.

**Железо**
- Raspberry Pi + камера на OpenFlexure-подобной платформе, масляный объектив ×100.
- Калибровка предметным микрометром (µm/px), flat-field, повторяемость фокуса.
- Отдельная калибровка Quality Gate под эту камеру.

**Инженерия**
- Отдельный git-репозиторий (R03).
- Серверные сессии вместо токенов в localStorage (S01).
- Фиксированные версии зависимостей.

### 6.3. Три–двенадцать месяцев
1. **Пилот в режиме silent mode** с одной лабораторией: HemoScan работает параллельно и не влияет на решения. Метрики:
   - согласие с врачом;
   - время проверки;
   - доля отклонённых снимков;
   - частота неоднозначных клеток.
2. **Протокол по CLSI H20-A2:** 2 × 200 клеток двумя морфологами, заранее зафиксированные метрики и доверительные интервалы (как требует аудит D04).
3. **Препринт или статья** с честными результатами. Это доказательство для инвесторов и регуляторов.
4. **Команда:**
   - клинический партнёр-гематолог (его нельзя заменить LLM — это уже записано в roadmap);
   - ML-инженер;
   - позже регуляторный консультант.
5. **Регуляторная стратегия:** консультация по классу изделия на целевом рынке. Начать систему качества: ISO 13485, IEC 62304, ISO 14971.
6. Гранты и акселераторы медтеха в вашей стране. Академия и QC Radar дают трекшн для заявки.

---

## 7. Что говорить жюри: три фразы

1. **Проблема:** «Анализ мазка крови до сих пор во многом ручной. Морфологов не хватает, особенно вне больших городов, а приборы цифровой морфологии стоят десятки тысяч долларов».
2. **Решение и отличие:** «HemoScan — ИИ-ассистент для дешёвого микроскопа. Он не просто выдаёт ответ, а показывает доказательства по каждой клетке, говорит, когда не уверен, и никогда не скрывает критический сигнал. Решение всегда за врачом — так же, как регуляторы требуют от таких систем».
3. **Бизнес:** «Начинаем с обучения морфологии и контроля качества — это не требует регистрации медизделия и сразу даёт данные и выручку. Затем переходим к клиническому ассистенту для малых лабораторий».

---

## 8. Факты и гипотезы — сводка

**Подтверждено источниками:**
- кто конкуренты, их разрешения и финансирование;
- цены Octopi против роботизированных микроскопов;
- статус PointCheck;
- существование DinoBloom, её лицензия и размеры;
- новые датасеты;
- утечка в C-NMC и её эффект;
- регуляторные даты ЕС;
- стандарт CLSI H20-A2;
- правила регистрации РФ и РК по данным консультантов.

**Мои гипотезы (проверить):**
- что главная боль малых лабораторий — цена, нехватка морфолога и контроль качества → проверить интервью с 5–10 лабораториями;
- что Academy и QC Radar можно продавать без регистрации медизделия → проверить у регуляторного консультанта;
- что DinoBloom-S улучшит устойчивость наших моделей → проверить экспериментом на внешнем датасете;
- все оценки 1–10 в таблице путей;
- цены и модель монетизации.

---

## Источники

- Innolitics — [AI/ML in Digital Pathology, 2026 Snapshot](https://innolitics.com/articles/ai-ml-in-digital-pathology-and-the-software-as-an-ivd-paradigm-snapshot/)
- Scopio Labs — [FDA и IVDR](https://www.mobihealthnews.com/news/scopio-labs-gains-de-novo-clearance-ai-bone-marrow-analysis-software-and-more-fda-clearances), [4-е разрешение FDA](https://scopiolabs.com/news/scopio-labs-receives-fourth-fda-clearance-elevating-digital-morphology-with-enhanced-ai-powered-rbc-and-platelet-capabilities/), [CBM](https://scopiolabs.com/news/scopio-labs-unveils-first-of-its-kind-ai-powered-solution-to-fully-automate-blood-morphology/), [Tracxn](https://tracxn.com/d/companies/scopio-labs/__M4bVDO2MJZWOd0GQcpNWSugsvkscC7vmSQeg4o6rXeY)
- [CellaVision для малых лабораторий](https://www.cellavision.com/products/solutions/solutions-small-labs)
- [SigTuple — BW Disrupt](https://www.bwdisrupt.com/article/sigtuple-raises-4-mn-in-extended-series-c-round-led-by-sidbi-venture-capital-528696)
- Noul — [Korea Biomedical Review](https://www.koreabiomed.com/news/articleView.html?idxno=31213), [Charité](https://www.prnewswire.com/news-releases/noul-supplies-ai-diagnostic-platform-milab-to-charite-europes-leading-university-hospital-302595983.html)
- Vision Hema / МЕКОС — [ЕСМ](https://eurosmed.ru/products/vision-hema-assist-gematologicheskij-skaner-analizator), [МЕКОС-Ц2](https://gkvector.com/catalog/opticheskoe-obrudovanie/biologicheskie-mikroskopy/laboratornye-i-medicinskie-mikroskopy/mekos-c2/)
- Octopi — [Medical Xpress 2026](https://medicalxpress.com/news/2026-02-microscope-malaria-diagnosis-ai.html), [bioRxiv](https://www.biorxiv.org/content/10.1101/684423v1), [Octopi 2.0 medRxiv](https://www.medrxiv.org/content/10.1101/2025.03.21.25324364v1)
- [OpenFlexure для малярии](https://www.researchsquare.com/article/rs-6809543/v1), [Inkwell](https://arxiv.org/pdf/2304.10200)
- Leuko PointCheck — [AJH 2026 (PubMed)](https://pubmed.ncbi.nlm.nih.gov/42132420/), [NCT06323447](https://clinicaltrials.gov/study/NCT06323447), [Leuko](https://leuko.com/for-clinicians/)
- [Sanguina AnemoCheck](https://femtechinsider.com/sanguinas-anemia-screening-app-anemocheck-adds-features-leveraging-new-clinical-study-results/)
- [CytoDiffusion — ScienceDaily](https://www.sciencedaily.com/releases/2026/01/260112214317.htm)
- DinoBloom — [arXiv](https://arxiv.org/abs/2404.05022), [GitHub](https://github.com/marrlab/DinoBloom)
- Датасеты — [TXL-PBC](https://www.nature.com/articles/s41597-025-05980-z), [Large-Scale PBC 2026](https://www.nature.com/articles/s41597-026-06761-y), [Munich 2025](https://www.nature.com/articles/s41597-025-06223-x), [WBCBench 2026](https://arxiv.org/html/2604.10797v1), [RBC multi-scanner](https://arxiv.org/pdf/2403.18468), [curated 14-class](https://zenodo.org/records/19126698)
- [C-NMC leakage-aware benchmark](https://arxiv.org/abs/2606.24944), [C-NMC TCIA](https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=52758223)
- [CLSI H20](https://clsi.org/shop/standards/h20/), [ICSH WBC reference](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12809377/)
- [Обзор практики цифровой морфологии (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11941716/)
- [Гематология в LMIC — Frontiers 2026](https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2026.1907331/full)
- Рынок — [Persistence](https://www.persistencemarketresearch.com/market-research/digital-morphology-analyzers-market.asp), [GII/TBRC](https://www.giiresearch.com/report/tbrc1942720-digital-cell-morphology-system-global-market.html), [SNS Insider](https://www.globenewswire.com/news-release/2026/08/28/3352674/0/en/hematology-analyzers-market-size-to-hit-11-63-billion-by-2035-as-ai-enabled-testing-expands-sns-insider.html)
- Обучение морфологии — [BMC Med Educ (1 034 пользователя)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12882271/), [BMC Med Educ (учебное ПО)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11921644)
- Регуляторика — [EU AI Act Omnibus (Gibson Dunn)](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/), [Morgan Lewis](https://www.morganlewis.com/pubs/2026/06/eu-approves-delays-and-other-amendments-to-certain-eu-ai-act-obligations-what-businesses-should-know), [РФ — certru](https://certru.ru/registracija-po-kak-medicinskogo-izdelija-v-2025-godu-v-rossii/), [Медвестник](https://medvestnik.ru/content/news/Roszdravnadzor-ujestochit-kontrol-za-primeneniem-medicinskogo-iskusstvennogo-intellekta.html), [РК — egov](https://egov.kz/cms/ru/services/2Fpass091_mz), [РК — сроки](https://regstandards.kz/service/registracziya-mediczinskih-izdelij-v-kazahstane/)
- Критерии жюри — [Great MedTech Pitch](https://dmd.umn.edu/medtechcomp), [HealthTech Investors](https://www.healthtechinvestors.com/pitch-competition), [MedTech World](https://med-tech.world/north-america/pitch/)
