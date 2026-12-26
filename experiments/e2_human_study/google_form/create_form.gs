// Собирает Google-форму опыта E2 из архива hemoscan_e2_form.zip на Google Диске.
// Если Google остановит скрипт по времени, запустите createForm ещё раз: он продолжит с того же места.
function createForm() {
  const t0 = Date.now(), P = PropertiesService.getScriptProperties();
  const found = DriveApp.getFilesByName('hemoscan_e2_form.zip');
  if (!found.hasNext()) throw new Error('Нет hemoscan_e2_form.zip на Диске');
  const files = {};
  Utilities.unzip(found.next().getBlob().setContentType('application/zip')).forEach(b => { files[b.getName()] = b; });
  const S = JSON.parse(files['spec.json'].getDataAsString('UTF-8')), Q = S.q;
  const pic = n => files[n].setContentType('image/jpeg');
  const choice = (form, title, list) => form.addMultipleChoiceItem().setTitle(title).setChoiceValues(list).setRequired(true);

  let form, st = JSON.parse(P.getProperty('state') || 'null');
  if (st && st.materials !== S.materials) throw new Error('Начата форма с другими материалами: очистите свойства скрипта');
  if (!st) {
    form = FormApp.create(S.title);
    form.setDescription(
      'Это школьный научный проект HemoScan (НИШ, Кокшетау). Авторы: Кузаиров Арман и Склярова Анастасия.\n\n' +
      'Мы проверяем, как подсказки искусственного интеллекта (ИИ) влияют на людей: помогают или мешают. Вы увидите 30 снимков клеток крови (3 блока по 10) и для каждой выберете тип. ' +
      'Медицинские знания не нужны, примеры будут перед глазами. Это займёт 10–15 минут.\n\n' +
      '• Школьникам младше 18 лет нужно письменное согласие родителей.\n• Участие добровольное: можно закрыть страницу в любой момент.\n' +
      '• Имя и почту мы не спрашиваем. Публикуем только общие результаты.\n• Снимки взяты из открытых научных наборов.\n' +
      '• Ответы не оцениваются. Это не медицинская проверка, диагнозов здесь нет.\n• Проходите один раз и без подсказок других людей.\n\n' +
      'Вопросы можно задать тому, кто прислал вам ссылку.');
    form.setCollectEmail(false).setLimitOneResponsePerUser(false).setAllowResponseEdits(false)
        .setShowLinkToRespondAgain(false).setPublishingSummary(false).setProgressBar(true)
        .setConfirmationMessage('Спасибо! Ответы записаны. Пожалуйста, не рассказывайте про клетки тем, кто ещё не проходил опрос.');
    st = { materials: S.materials, form: form.getId(), page: -1, item: 0, pages: [] };
    st.consent = form.addMultipleChoiceItem().setTitle(Q.consent).setRequired(true).setChoiceValues(S.consent).getId();
    const about = form.addPageBreakItem().setTitle('Несколько вопросов о вас'); st.about = about.getId();
    choice(form, Q.first, S.first);
    choice(form, Q.role, S.role);
    choice(form, Q.experience, S.experience);
    choice(form, Q.ai_use, S.ai_use);
    st.birthday = choice(form, Q.birthday, S.birthday).setHelpText('Нужно только для того, чтобы случайно разделить участников на три группы.').getId();
    st.page = 0; P.setProperty('state', JSON.stringify(st));
  } else form = FormApp.openById(st.form);

  while (st.page < S.pages.length) {
    const p = S.pages[st.page];
    if (st.item === 0) {
      const br = form.addPageBreakItem().setTitle(p.title).setHelpText(p.text);
      form.addImageItem().setTitle('Примеры клеток').setImage(pic('examples.jpg')).setWidth(560);
      st.pages.push(br.getId());
    }
    while (st.item < p.questions.length) {
      const q = p.questions[st.item];
      form.addImageItem().setImage(pic(q[1])).setWidth(560);
      choice(form, q[0], S.options);
      st.item++; P.setProperty('state', JSON.stringify(st));
      if (Date.now() - t0 > 300000) { Logger.log('Готово блоков: ' + st.page + ', запустите ещё раз'); return; }
    }
    st.page++; st.item = 0; P.setProperty('state', JSON.stringify(st));
  }

  if (!st.last) {
    const last = form.addPageBreakItem().setTitle('Почти всё'); st.last = last.getId();
    form.addScaleItem().setTitle(Q.trust_ai).setBounds(1, 5).setLabels('совсем нет', 'полностью').setRequired(true);
    form.addScaleItem().setTitle(Q.hemoscan_help).setBounds(1, 5).setLabels('совсем нет', 'очень').setRequired(true);
    form.addParagraphTextItem().setTitle(Q.comment);
    P.setProperty('state', JSON.stringify(st));
  }
  // Переходы: группа видит только свои три блока, потом сразу последнюю страницу.
  const page = id => form.getItemById(id).asPageBreakItem(), mc = id => form.getItemById(id).asMultipleChoiceItem();
  const c = mc(st.consent), b = mc(st.birthday);
  c.setChoices([c.createChoice(S.consent[0], page(st.about)), c.createChoice(S.consent[1], FormApp.PageNavigationType.SUBMIT)]);
  b.setChoices(S.birthday.map((v, g) => b.createChoice(v, page(st.pages[g * 3]))));
  page(st.pages[3]).setGoToPage(page(st.last));
  page(st.pages[6]).setGoToPage(page(st.last));
  Logger.log('ГОТОВО. Вопросов и картинок: ' + form.getItems().length);
  Logger.log('Для участников: ' + form.getPublishedUrl());
  Logger.log('Для редактирования: ' + form.getEditUrl());
}
