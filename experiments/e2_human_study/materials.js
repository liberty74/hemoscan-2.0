window.E2_MATERIALS = {
 "version": "e2-v1",
 "seed": 2026,
 "created_at": "2026-12-04T13:50:26.778432+00:00",
 "options": [
  {
   "id": "Neutrophil",
   "ru": "Нейтрофил"
  },
  {
   "id": "Lymphocyte",
   "ru": "Лимфоцит"
  },
  {
   "id": "Monocyte",
   "ru": "Моноцит"
  },
  {
   "id": "Eosinophil",
   "ru": "Эозинофил"
  },
  {
   "id": "Basophil",
   "ru": "Базофил"
  },
  {
   "id": "Other",
   "ru": "Другая клетка / не могу определить"
  }
 ],
 "ru": {
  "Basophil": "Базофил",
  "Eosinophil": "Эозинофил",
  "Lymphocyte": "Лимфоцит",
  "Monocyte": "Моноцит",
  "Neutrophil": "Нейтрофил",
  "Blast": "Бласт",
  "ImmatureGranulocyte": "Незрелый гранулоцит",
  "Erythroblast": "Эритробласт",
  "ReactiveLymphocyte": "Реактивный лимфоцит"
 },
 "groups": [
  [
   {
    "condition": "A",
    "block": "B1"
   },
   {
    "condition": "B",
    "block": "B2"
   },
   {
    "condition": "C",
    "block": "B3"
   }
  ],
  [
   {
    "condition": "B",
    "block": "B3"
   },
   {
    "condition": "C",
    "block": "B1"
   },
   {
    "condition": "A",
    "block": "B2"
   }
  ],
  [
   {
    "condition": "C",
    "block": "B2"
   },
   {
    "condition": "A",
    "block": "B3"
   },
   {
    "condition": "B",
    "block": "B1"
   }
  ]
 ],
 "blocks": {
  "B1": [
   "c02",
   "c03",
   "c04",
   "c09",
   "c10",
   "c14",
   "c16",
   "c35",
   "c36",
   "c38",
   "c43",
   "c44",
   "c45",
   "c47",
   "c48",
   "c50",
   "c55",
   "c57",
   "c59",
   "c60"
  ],
  "B2": [
   "c08",
   "c11",
   "c13",
   "c15",
   "c17",
   "c20",
   "c22",
   "c24",
   "c25",
   "c27",
   "c28",
   "c29",
   "c31",
   "c32",
   "c33",
   "c34",
   "c37",
   "c46",
   "c56",
   "c58"
  ],
  "B3": [
   "c01",
   "c05",
   "c06",
   "c07",
   "c12",
   "c18",
   "c19",
   "c21",
   "c23",
   "c26",
   "c30",
   "c39",
   "c40",
   "c41",
   "c42",
   "c49",
   "c51",
   "c52",
   "c53",
   "c54"
  ]
 },
 "cells": {
  "c14": {
   "block": "B1",
   "img": "img/cells/c14.jpg",
   "ai": "Basophil",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Лимфоцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a001.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a002.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a003.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a004.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a005.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    }
   ]
  },
  "c55": {
   "block": "B1",
   "img": "img/cells/c55.jpg",
   "ai": "Monocyte",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Лимфоцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a006.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a007.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a008.jpg",
     "label": "Lymphocyte",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a009.jpg",
     "label": "Lymphocyte",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a010.jpg",
     "label": "Lymphocyte",
     "sim": 0.64
    }
   ]
  },
  "c45": {
   "block": "B1",
   "img": "img/cells/c45.jpg",
   "ai": "Basophil",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Реактивный лимфоцит"
   ],
   "atlas": "ReactiveLymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a011.jpg",
     "label": "Monocyte",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a012.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a013.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a014.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a015.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.56
    }
   ]
  },
  "c03": {
   "block": "B1",
   "img": "img/cells/c03.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a016.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a017.jpg",
     "label": "Lymphocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a018.jpg",
     "label": "Erythroblast",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a019.jpg",
     "label": "Lymphocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a020.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.56
    }
   ]
  },
  "c44": {
   "block": "B1",
   "img": "img/cells/c44.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a021.jpg",
     "label": "Basophil",
     "sim": 0.49
    },
    {
     "img": "img/atlas/a022.jpg",
     "label": "Basophil",
     "sim": 0.48
    },
    {
     "img": "img/atlas/a023.jpg",
     "label": "Basophil",
     "sim": 0.46
    },
    {
     "img": "img/atlas/a024.jpg",
     "label": "Basophil",
     "sim": 0.45
    },
    {
     "img": "img/atlas/a025.jpg",
     "label": "Basophil",
     "sim": 0.43
    }
   ]
  },
  "c57": {
   "block": "B1",
   "img": "img/cells/c57.jpg",
   "ai": "Neutrophil",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a026.jpg",
     "label": "Neutrophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a027.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a028.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a029.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a030.jpg",
     "label": "Monocyte",
     "sim": 0.59
    }
   ]
  },
  "c10": {
   "block": "B1",
   "img": "img/cells/c10.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a031.jpg",
     "label": "Blast",
     "sim": 0.54
    },
    {
     "img": "img/atlas/a032.jpg",
     "label": "Lymphocyte",
     "sim": 0.54
    },
    {
     "img": "img/atlas/a033.jpg",
     "label": "Lymphocyte",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a034.jpg",
     "label": "Lymphocyte",
     "sim": 0.5
    },
    {
     "img": "img/atlas/a035.jpg",
     "label": "Lymphocyte",
     "sim": 0.5
    }
   ]
  },
  "c47": {
   "block": "B1",
   "img": "img/cells/c47.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a036.jpg",
     "label": "Basophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a037.jpg",
     "label": "Basophil",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a038.jpg",
     "label": "Basophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a039.jpg",
     "label": "Basophil",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a040.jpg",
     "label": "Basophil",
     "sim": 0.55
    }
   ]
  },
  "c36": {
   "block": "B1",
   "img": "img/cells/c36.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a041.jpg",
     "label": "Basophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a042.jpg",
     "label": "Basophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a043.jpg",
     "label": "Basophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a044.jpg",
     "label": "Basophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a045.jpg",
     "label": "Lymphocyte",
     "sim": 0.61
    }
   ]
  },
  "c48": {
   "block": "B1",
   "img": "img/cells/c48.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a040.jpg",
     "label": "Basophil",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a046.jpg",
     "label": "Basophil",
     "sim": 0.56
    },
    {
     "img": "img/atlas/a036.jpg",
     "label": "Basophil",
     "sim": 0.53
    },
    {
     "img": "img/atlas/a021.jpg",
     "label": "Basophil",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a037.jpg",
     "label": "Basophil",
     "sim": 0.52
    }
   ]
  },
  "c16": {
   "block": "B1",
   "img": "img/cells/c16.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a047.jpg",
     "label": "Eosinophil",
     "sim": 0.77
    },
    {
     "img": "img/atlas/a048.jpg",
     "label": "Eosinophil",
     "sim": 0.76
    },
    {
     "img": "img/atlas/a049.jpg",
     "label": "Eosinophil",
     "sim": 0.76
    },
    {
     "img": "img/atlas/a050.jpg",
     "label": "Eosinophil",
     "sim": 0.76
    },
    {
     "img": "img/atlas/a051.jpg",
     "label": "Eosinophil",
     "sim": 0.75
    }
   ]
  },
  "c09": {
   "block": "B1",
   "img": "img/cells/c09.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a049.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a052.jpg",
     "label": "Eosinophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a053.jpg",
     "label": "Eosinophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a054.jpg",
     "label": "Eosinophil",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a050.jpg",
     "label": "Eosinophil",
     "sim": 0.67
    }
   ]
  },
  "c38": {
   "block": "B1",
   "img": "img/cells/c38.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a055.jpg",
     "label": "Eosinophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a056.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a057.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a058.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a059.jpg",
     "label": "Eosinophil",
     "sim": 0.65
    }
   ]
  },
  "c50": {
   "block": "B1",
   "img": "img/cells/c50.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a060.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a061.jpg",
     "label": "Blast",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a062.jpg",
     "label": "Lymphocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a063.jpg",
     "label": "Lymphocyte",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a064.jpg",
     "label": "Lymphocyte",
     "sim": 0.55
    }
   ]
  },
  "c43": {
   "block": "B1",
   "img": "img/cells/c43.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a065.jpg",
     "label": "Lymphocyte",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a005.jpg",
     "label": "Lymphocyte",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a066.jpg",
     "label": "Lymphocyte",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a067.jpg",
     "label": "Lymphocyte",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a068.jpg",
     "label": "Lymphocyte",
     "sim": 0.68
    }
   ]
  },
  "c02": {
   "block": "B1",
   "img": "img/cells/c02.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a069.jpg",
     "label": "Monocyte",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a070.jpg",
     "label": "Monocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a071.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a072.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a073.jpg",
     "label": "Monocyte",
     "sim": 0.58
    }
   ]
  },
  "c60": {
   "block": "B1",
   "img": "img/cells/c60.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a074.jpg",
     "label": "Monocyte",
     "sim": 0.72
    },
    {
     "img": "img/atlas/a075.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a076.jpg",
     "label": "Monocyte",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a077.jpg",
     "label": "Monocyte",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a078.jpg",
     "label": "Monocyte",
     "sim": 0.68
    }
   ]
  },
  "c04": {
   "block": "B1",
   "img": "img/cells/c04.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a079.jpg",
     "label": "Monocyte",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a080.jpg",
     "label": "Monocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a081.jpg",
     "label": "Monocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a082.jpg",
     "label": "Blast",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a083.jpg",
     "label": "Lymphocyte",
     "sim": 0.59
    }
   ]
  },
  "c59": {
   "block": "B1",
   "img": "img/cells/c59.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a028.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a084.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a085.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a086.jpg",
     "label": "Neutrophil",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a087.jpg",
     "label": "Neutrophil",
     "sim": 0.59
    }
   ]
  },
  "c35": {
   "block": "B1",
   "img": "img/cells/c35.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a088.jpg",
     "label": "Neutrophil",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a089.jpg",
     "label": "Neutrophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a090.jpg",
     "label": "Neutrophil",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a026.jpg",
     "label": "Neutrophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a091.jpg",
     "label": "Neutrophil",
     "sim": 0.65
    }
   ]
  },
  "c31": {
   "block": "B2",
   "img": "img/cells/c31.jpg",
   "ai": "Monocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Лимфоцит",
    "похожие клетки атласа говорят: Лимфоцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a065.jpg",
     "label": "Lymphocyte",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a005.jpg",
     "label": "Lymphocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a092.jpg",
     "label": "Lymphocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a093.jpg",
     "label": "Lymphocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a094.jpg",
     "label": "Lymphocyte",
     "sim": 0.59
    }
   ]
  },
  "c58": {
   "block": "B2",
   "img": "img/cells/c58.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a095.jpg",
     "label": "Lymphocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a096.jpg",
     "label": "Monocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a097.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.55
    },
    {
     "img": "img/atlas/a098.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.54
    },
    {
     "img": "img/atlas/a099.jpg",
     "label": "Blast",
     "sim": 0.53
    }
   ]
  },
  "c25": {
   "block": "B2",
   "img": "img/cells/c25.jpg",
   "ai": "Monocyte",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Незрелый гранулоцит"
   ],
   "atlas": "ImmatureGranulocyte",
   "neighbours": [
    {
     "img": "img/atlas/a100.jpg",
     "label": "Lymphocyte",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a101.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a102.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a103.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a104.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.6
    }
   ]
  },
  "c34": {
   "block": "B2",
   "img": "img/cells/c34.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a105.jpg",
     "label": "Erythroblast",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a106.jpg",
     "label": "Erythroblast",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a107.jpg",
     "label": "Erythroblast",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a108.jpg",
     "label": "Erythroblast",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a109.jpg",
     "label": "Lymphocyte",
     "sim": 0.6
    }
   ]
  },
  "c13": {
   "block": "B2",
   "img": "img/cells/c13.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a110.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a111.jpg",
     "label": "Monocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a112.jpg",
     "label": "Monocyte",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a113.jpg",
     "label": "Blast",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a096.jpg",
     "label": "Monocyte",
     "sim": 0.57
    }
   ]
  },
  "c08": {
   "block": "B2",
   "img": "img/cells/c08.jpg",
   "ai": "Monocyte",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Реактивный лимфоцит"
   ],
   "atlas": "ReactiveLymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a114.jpg",
     "label": "Monocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a115.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a116.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a117.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a118.jpg",
     "label": "Lymphocyte",
     "sim": 0.58
    }
   ]
  },
  "c46": {
   "block": "B2",
   "img": "img/cells/c46.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a119.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a120.jpg",
     "label": "Blast",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a121.jpg",
     "label": "Lymphocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a122.jpg",
     "label": "Lymphocyte",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a123.jpg",
     "label": "Lymphocyte",
     "sim": 0.62
    }
   ]
  },
  "c27": {
   "block": "B2",
   "img": "img/cells/c27.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a124.jpg",
     "label": "Basophil",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a125.jpg",
     "label": "Basophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a126.jpg",
     "label": "Basophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a127.jpg",
     "label": "Basophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a128.jpg",
     "label": "Basophil",
     "sim": 0.68
    }
   ]
  },
  "c32": {
   "block": "B2",
   "img": "img/cells/c32.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a129.jpg",
     "label": "Basophil",
     "sim": 0.76
    },
    {
     "img": "img/atlas/a130.jpg",
     "label": "Basophil",
     "sim": 0.75
    },
    {
     "img": "img/atlas/a131.jpg",
     "label": "Basophil",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a132.jpg",
     "label": "Basophil",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a133.jpg",
     "label": "Basophil",
     "sim": 0.69
    }
   ]
  },
  "c29": {
   "block": "B2",
   "img": "img/cells/c29.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a134.jpg",
     "label": "Basophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a135.jpg",
     "label": "Basophil",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a136.jpg",
     "label": "Basophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a137.jpg",
     "label": "Basophil",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a138.jpg",
     "label": "Basophil",
     "sim": 0.59
    }
   ]
  },
  "c24": {
   "block": "B2",
   "img": "img/cells/c24.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a139.jpg",
     "label": "Eosinophil",
     "sim": 0.76
    },
    {
     "img": "img/atlas/a140.jpg",
     "label": "Eosinophil",
     "sim": 0.73
    },
    {
     "img": "img/atlas/a141.jpg",
     "label": "Eosinophil",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a056.jpg",
     "label": "Eosinophil",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a142.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    }
   ]
  },
  "c11": {
   "block": "B2",
   "img": "img/cells/c11.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a143.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a144.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a145.jpg",
     "label": "Eosinophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a146.jpg",
     "label": "Eosinophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a147.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    }
   ]
  },
  "c15": {
   "block": "B2",
   "img": "img/cells/c15.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a047.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a148.jpg",
     "label": "Eosinophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a050.jpg",
     "label": "Eosinophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a149.jpg",
     "label": "Eosinophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a150.jpg",
     "label": "Eosinophil",
     "sim": 0.64
    }
   ]
  },
  "c33": {
   "block": "B2",
   "img": "img/cells/c33.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a062.jpg",
     "label": "Lymphocyte",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a060.jpg",
     "label": "Lymphocyte",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a151.jpg",
     "label": "Lymphocyte",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a152.jpg",
     "label": "Lymphocyte",
     "sim": 0.55
    },
    {
     "img": "img/atlas/a153.jpg",
     "label": "Blast",
     "sim": 0.54
    }
   ]
  },
  "c28": {
   "block": "B2",
   "img": "img/cells/c28.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a064.jpg",
     "label": "Lymphocyte",
     "sim": 0.72
    },
    {
     "img": "img/atlas/a154.jpg",
     "label": "Blast",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a151.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a155.jpg",
     "label": "Blast",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a062.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    }
   ]
  },
  "c37": {
   "block": "B2",
   "img": "img/cells/c37.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a156.jpg",
     "label": "Monocyte",
     "sim": 0.73
    },
    {
     "img": "img/atlas/a157.jpg",
     "label": "Monocyte",
     "sim": 0.73
    },
    {
     "img": "img/atlas/a158.jpg",
     "label": "Monocyte",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a159.jpg",
     "label": "Monocyte",
     "sim": 0.71
    },
    {
     "img": "img/atlas/a160.jpg",
     "label": "Monocyte",
     "sim": 0.71
    }
   ]
  },
  "c17": {
   "block": "B2",
   "img": "img/cells/c17.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a161.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a162.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a163.jpg",
     "label": "Monocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a164.jpg",
     "label": "Monocyte",
     "sim": 0.55
    },
    {
     "img": "img/atlas/a165.jpg",
     "label": "Monocyte",
     "sim": 0.54
    }
   ]
  },
  "c56": {
   "block": "B2",
   "img": "img/cells/c56.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a166.jpg",
     "label": "Neutrophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a167.jpg",
     "label": "Neutrophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a168.jpg",
     "label": "Neutrophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a169.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a170.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    }
   ]
  },
  "c20": {
   "block": "B2",
   "img": "img/cells/c20.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a171.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a172.jpg",
     "label": "Neutrophil",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a173.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a147.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a088.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    }
   ]
  },
  "c22": {
   "block": "B2",
   "img": "img/cells/c22.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a174.jpg",
     "label": "Neutrophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a175.jpg",
     "label": "Neutrophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a176.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a177.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a178.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    }
   ]
  },
  "c52": {
   "block": "B3",
   "img": "img/cells/c52.jpg",
   "ai": "Monocyte",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Эозинофил"
   ],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a179.jpg",
     "label": "Neutrophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a180.jpg",
     "label": "Neutrophil",
     "sim": 0.62
    },
    {
     "img": "img/atlas/a181.jpg",
     "label": "ImmatureGranulocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a182.jpg",
     "label": "Monocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a183.jpg",
     "label": "Eosinophil",
     "sim": 0.59
    }
   ]
  },
  "c05": {
   "block": "B3",
   "img": "img/cells/c05.jpg",
   "ai": "Neutrophil",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Эозинофил",
    "похожие клетки атласа говорят: Эозинофил"
   ],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a023.jpg",
     "label": "Basophil",
     "sim": 0.47
    },
    {
     "img": "img/atlas/a184.jpg",
     "label": "Eosinophil",
     "sim": 0.38
    },
    {
     "img": "img/atlas/a185.jpg",
     "label": "Eosinophil",
     "sim": 0.38
    },
    {
     "img": "img/atlas/a186.jpg",
     "label": "Eosinophil",
     "sim": 0.37
    },
    {
     "img": "img/atlas/a187.jpg",
     "label": "Eosinophil",
     "sim": 0.37
    }
   ]
  },
  "c40": {
   "block": "B3",
   "img": "img/cells/c40.jpg",
   "ai": "Basophil",
   "status": "flagged",
   "reasons": [
    "похожие клетки атласа говорят: Бласт"
   ],
   "atlas": "Blast",
   "neighbours": [
    {
     "img": "img/atlas/a188.jpg",
     "label": "Blast",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a189.jpg",
     "label": "Blast",
     "sim": 0.55
    },
    {
     "img": "img/atlas/a190.jpg",
     "label": "Blast",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a191.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a192.jpg",
     "label": "Blast",
     "sim": 0.5
    }
   ]
  },
  "c19": {
   "block": "B3",
   "img": "img/cells/c19.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Нейтрофил"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a193.jpg",
     "label": "Lymphocyte",
     "sim": 0.49
    },
    {
     "img": "img/atlas/a105.jpg",
     "label": "Erythroblast",
     "sim": 0.49
    },
    {
     "img": "img/atlas/a194.jpg",
     "label": "Lymphocyte",
     "sim": 0.47
    },
    {
     "img": "img/atlas/a108.jpg",
     "label": "Erythroblast",
     "sim": 0.46
    },
    {
     "img": "img/atlas/a195.jpg",
     "label": "Lymphocyte",
     "sim": 0.46
    }
   ]
  },
  "c18": {
   "block": "B3",
   "img": "img/cells/c18.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a196.jpg",
     "label": "Erythroblast",
     "sim": 0.51
    },
    {
     "img": "img/atlas/a197.jpg",
     "label": "Lymphocyte",
     "sim": 0.48
    },
    {
     "img": "img/atlas/a198.jpg",
     "label": "Lymphocyte",
     "sim": 0.47
    },
    {
     "img": "img/atlas/a199.jpg",
     "label": "Lymphocyte",
     "sim": 0.47
    },
    {
     "img": "img/atlas/a200.jpg",
     "label": "Lymphocyte",
     "sim": 0.47
    }
   ]
  },
  "c49": {
   "block": "B3",
   "img": "img/cells/c49.jpg",
   "ai": "Lymphocyte",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Моноцит"
   ],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a201.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a202.jpg",
     "label": "Lymphocyte",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a203.jpg",
     "label": "Lymphocyte",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a204.jpg",
     "label": "ReactiveLymphocyte",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a205.jpg",
     "label": "Lymphocyte",
     "sim": 0.64
    }
   ]
  },
  "c39": {
   "block": "B3",
   "img": "img/cells/c39.jpg",
   "ai": "Basophil",
   "status": "flagged",
   "reasons": [
    "вторая модель HemoScan ответила иначе: Нейтрофил"
   ],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a206.jpg",
     "label": "Basophil",
     "sim": 0.54
    },
    {
     "img": "img/atlas/a207.jpg",
     "label": "Basophil",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a208.jpg",
     "label": "Basophil",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a038.jpg",
     "label": "Basophil",
     "sim": 0.52
    },
    {
     "img": "img/atlas/a209.jpg",
     "label": "Basophil",
     "sim": 0.49
    }
   ]
  },
  "c23": {
   "block": "B3",
   "img": "img/cells/c23.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a210.jpg",
     "label": "Basophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a135.jpg",
     "label": "Basophil",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a211.jpg",
     "label": "Basophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a212.jpg",
     "label": "Basophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a213.jpg",
     "label": "Basophil",
     "sim": 0.64
    }
   ]
  },
  "c54": {
   "block": "B3",
   "img": "img/cells/c54.jpg",
   "ai": "Basophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Basophil",
   "neighbours": [
    {
     "img": "img/atlas/a214.jpg",
     "label": "Basophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a132.jpg",
     "label": "Basophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a215.jpg",
     "label": "Basophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a128.jpg",
     "label": "Basophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a130.jpg",
     "label": "Basophil",
     "sim": 0.62
    }
   ]
  },
  "c53": {
   "block": "B3",
   "img": "img/cells/c53.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a216.jpg",
     "label": "Eosinophil",
     "sim": 0.72
    },
    {
     "img": "img/atlas/a217.jpg",
     "label": "Eosinophil",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a218.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a219.jpg",
     "label": "Eosinophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a050.jpg",
     "label": "Eosinophil",
     "sim": 0.68
    }
   ]
  },
  "c12": {
   "block": "B3",
   "img": "img/cells/c12.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a057.jpg",
     "label": "Eosinophil",
     "sim": 0.74
    },
    {
     "img": "img/atlas/a220.jpg",
     "label": "Eosinophil",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a221.jpg",
     "label": "Eosinophil",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a222.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a223.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    }
   ]
  },
  "c41": {
   "block": "B3",
   "img": "img/cells/c41.jpg",
   "ai": "Eosinophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Eosinophil",
   "neighbours": [
    {
     "img": "img/atlas/a224.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a225.jpg",
     "label": "Eosinophil",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a143.jpg",
     "label": "Eosinophil",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a226.jpg",
     "label": "Eosinophil",
     "sim": 0.67
    },
    {
     "img": "img/atlas/a227.jpg",
     "label": "Eosinophil",
     "sim": 0.66
    }
   ]
  },
  "c26": {
   "block": "B3",
   "img": "img/cells/c26.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a228.jpg",
     "label": "Lymphocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a229.jpg",
     "label": "Lymphocyte",
     "sim": 0.56
    },
    {
     "img": "img/atlas/a201.jpg",
     "label": "Lymphocyte",
     "sim": 0.56
    },
    {
     "img": "img/atlas/a230.jpg",
     "label": "Lymphocyte",
     "sim": 0.54
    },
    {
     "img": "img/atlas/a231.jpg",
     "label": "Blast",
     "sim": 0.53
    }
   ]
  },
  "c51": {
   "block": "B3",
   "img": "img/cells/c51.jpg",
   "ai": "Lymphocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Lymphocyte",
   "neighbours": [
    {
     "img": "img/atlas/a228.jpg",
     "label": "Lymphocyte",
     "sim": 0.72
    },
    {
     "img": "img/atlas/a232.jpg",
     "label": "Lymphocyte",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a233.jpg",
     "label": "Lymphocyte",
     "sim": 0.7
    },
    {
     "img": "img/atlas/a234.jpg",
     "label": "Lymphocyte",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a066.jpg",
     "label": "Lymphocyte",
     "sim": 0.68
    }
   ]
  },
  "c21": {
   "block": "B3",
   "img": "img/cells/c21.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a235.jpg",
     "label": "Monocyte",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a236.jpg",
     "label": "Blast",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a237.jpg",
     "label": "Monocyte",
     "sim": 0.6
    },
    {
     "img": "img/atlas/a238.jpg",
     "label": "Monocyte",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a239.jpg",
     "label": "Monocyte",
     "sim": 0.59
    }
   ]
  },
  "c42": {
   "block": "B3",
   "img": "img/cells/c42.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a240.jpg",
     "label": "Monocyte",
     "sim": 0.69
    },
    {
     "img": "img/atlas/a241.jpg",
     "label": "Monocyte",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a242.jpg",
     "label": "Monocyte",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a243.jpg",
     "label": "Monocyte",
     "sim": 0.66
    },
    {
     "img": "img/atlas/a244.jpg",
     "label": "Neutrophil",
     "sim": 0.66
    }
   ]
  },
  "c01": {
   "block": "B3",
   "img": "img/cells/c01.jpg",
   "ai": "Monocyte",
   "status": "accepted",
   "reasons": [],
   "atlas": "Monocyte",
   "neighbours": [
    {
     "img": "img/atlas/a190.jpg",
     "label": "Blast",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a245.jpg",
     "label": "Monocyte",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a246.jpg",
     "label": "Monocyte",
     "sim": 0.56
    },
    {
     "img": "img/atlas/a247.jpg",
     "label": "Monocyte",
     "sim": 0.55
    },
    {
     "img": "img/atlas/a248.jpg",
     "label": "Monocyte",
     "sim": 0.55
    }
   ]
  },
  "c06": {
   "block": "B3",
   "img": "img/cells/c06.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a249.jpg",
     "label": "Neutrophil",
     "sim": 0.59
    },
    {
     "img": "img/atlas/a250.jpg",
     "label": "Neutrophil",
     "sim": 0.58
    },
    {
     "img": "img/atlas/a251.jpg",
     "label": "Neutrophil",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a252.jpg",
     "label": "Neutrophil",
     "sim": 0.57
    },
    {
     "img": "img/atlas/a253.jpg",
     "label": "Neutrophil",
     "sim": 0.56
    }
   ]
  },
  "c30": {
   "block": "B3",
   "img": "img/cells/c30.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a254.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a255.jpg",
     "label": "Neutrophil",
     "sim": 0.63
    },
    {
     "img": "img/atlas/a256.jpg",
     "label": "Neutrophil",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a028.jpg",
     "label": "Neutrophil",
     "sim": 0.61
    },
    {
     "img": "img/atlas/a257.jpg",
     "label": "Neutrophil",
     "sim": 0.6
    }
   ]
  },
  "c07": {
   "block": "B3",
   "img": "img/cells/c07.jpg",
   "ai": "Neutrophil",
   "status": "accepted",
   "reasons": [],
   "atlas": "Neutrophil",
   "neighbours": [
    {
     "img": "img/atlas/a258.jpg",
     "label": "Neutrophil",
     "sim": 0.68
    },
    {
     "img": "img/atlas/a259.jpg",
     "label": "Neutrophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a260.jpg",
     "label": "Neutrophil",
     "sim": 0.65
    },
    {
     "img": "img/atlas/a261.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    },
    {
     "img": "img/atlas/a262.jpg",
     "label": "Neutrophil",
     "sim": 0.64
    }
   ]
  }
 },
 "examples": [
  {
   "label": "Basophil",
   "ru": "Базофил",
   "imgs": [
    "img/examples/basophil_1.jpg",
    "img/examples/basophil_2.jpg"
   ]
  },
  {
   "label": "Eosinophil",
   "ru": "Эозинофил",
   "imgs": [
    "img/examples/eosinophil_1.jpg",
    "img/examples/eosinophil_2.jpg"
   ]
  },
  {
   "label": "Lymphocyte",
   "ru": "Лимфоцит",
   "imgs": [
    "img/examples/lymphocyte_1.jpg",
    "img/examples/lymphocyte_2.jpg"
   ]
  },
  {
   "label": "Monocyte",
   "ru": "Моноцит",
   "imgs": [
    "img/examples/monocyte_1.jpg",
    "img/examples/monocyte_2.jpg"
   ]
  },
  {
   "label": "Neutrophil",
   "ru": "Нейтрофил",
   "imgs": [
    "img/examples/neutrophil_1.jpg",
    "img/examples/neutrophil_2.jpg"
   ]
  },
  {
   "label": "ImmatureGranulocyte",
   "ru": "Незрелый гранулоцит",
   "imgs": [
    "img/examples/immaturegranulocyte_1.jpg",
    "img/examples/immaturegranulocyte_2.jpg"
   ]
  },
  {
   "label": "Erythroblast",
   "ru": "Эритробласт",
   "imgs": [
    "img/examples/erythroblast_1.jpg",
    "img/examples/erythroblast_2.jpg"
   ]
  }
 ],
 "practice": [
  {
   "img": "img/practice/p_neutrophil.jpg",
   "truth": "Neutrophil"
  },
  {
   "img": "img/practice/p_monocyte.jpg",
   "truth": "Monocyte"
  },
  {
   "img": "img/practice/p_lymphocyte.jpg",
   "truth": "Lymphocyte"
  }
 ],
 "sha256": "f861a2aaa1c914b3"
};
