"""Command line for the CyberDeck.

    python -m hemoscan_edge state    --port /dev/ttyACM0
    python -m hemoscan_edge selftest --port /dev/ttyACM0 --camera pi --cycles 100
    python -m hemoscan_edge scan     --port /dev/ttyACM0 --camera pi --fields 30
    python -m hemoscan_edge upload   --scan SCAN-... --api http://server:8000 --token ...

Add ``--sim`` to any command to run against the simulated robot and camera.
"""

from __future__ import annotations

import argparse
import os
import sys

from .camera import Camera, Esp32Camera, PiCamera
from .focus import FocusConfig, autofocus
from .robot import RobotClient, RobotError, SerialLink
from .scan import ScanConfig, Scanner, StageCalibration
from .smart_stop import StopRule
from .selftest import repeatability
from .sim import SimCamera, SimRobot
from .spool import Spool
from .uploader import CaseUploader, UploadError


def _hardware(args) -> tuple[RobotClient, Camera, StageCalibration]:
    calib = StageCalibration.load(args.calib) if args.calib else StageCalibration()
    if args.sim:
        sim = SimRobot()
        return RobotClient(sim), SimCamera(sim), calib
    if not args.port:
        sys.exit("Укажите --port (например /dev/ttyACM0 или COM5) или --sim")
    robot = RobotClient(SerialLink(args.port))
    if args.camera == "pi":
        camera: Camera = PiCamera()
    elif args.camera and args.camera.startswith("http"):
        camera = Esp32Camera(args.camera)
    else:
        sys.exit("Укажите --camera pi или --camera http://<ip-esp32-cam>")
    return robot, camera, calib


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hemoscan_edge", description="HemoScan CyberDeck")
    p.add_argument("--sim", action="store_true", help="симулятор робота и камеры")
    p.add_argument("--port", help="USB-порт робота")
    p.add_argument("--camera", help="pi или http://<ip-esp32-cam>")
    p.add_argument("--calib", help="JSON калибровки столика и камеры")
    p.add_argument("--spool", default=os.path.expanduser("~/hemoscan_spool"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    sub.add_parser("home")
    st = sub.add_parser("selftest")
    st.add_argument("--cycles", type=int, default=100)
    st.add_argument("--point", type=int, nargs=3, default=[5000, 5000, 3000])
    fc = sub.add_parser("focus")
    fc.add_argument("--xyz", type=int, nargs=3, default=[5000, 5000, 3000])
    sc = sub.add_parser("scan")
    sc.add_argument("--fields", type=int, default=30)
    sc.add_argument("--area", type=float, nargs=2, default=[800.0, 600.0], help="ширина и высота, мкм")
    sc.add_argument("--origin", type=int, nargs=2, default=[2000, 2000])
    sc.add_argument("--z", type=int, default=3000, help="ожидаемый фокус, шаги")
    sc.add_argument("--smart-stop", action="store_true", help="снимать, пока не наберётся нужное число лейкоцитов")
    sc.add_argument("--half-width", type=float, default=0.10, help="точность доли в формуле, ± (по умолчанию 0,10)")
    sc.add_argument("--detect", type=float, default=None, help="увидеть популяцию этой доли, например 0.01")
    sc.add_argument("--min-fields", type=int, default=5)
    sv = sub.add_parser("serve", help="локальный API для страницы «Сканер»")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--listen", type=int, default=8765, help="порт API")
    sv.add_argument("--key", default=os.environ.get("HEMOSCAN_DECK_KEY", ""), help="ключ доступа (≥ 12 символов)")
    sv.add_argument("--allow-origin", nargs="+", default=["http://localhost:5173", "http://localhost:5174"])
    sv.add_argument("--device-id", default="DECK-01")
    sv.add_argument("--device-key", default=os.environ.get("HEMOSCAN_DEVICE_KEY", ""),
                    help="ключ плат стенда (лицо ESP32, датчики ESP8266), ≥ 12 символов; пусто — стенд выключен")
    sv.add_argument("--analyzer", default=os.path.expanduser("~/hemoscan/analyze.py"),
                    help="analyze.py для анализа кадра на кибердеке")
    sv.add_argument("--no-beacon", action="store_true", help="не рассылать адрес кибердека платам")
    up = sub.add_parser("upload")
    up.add_argument("--scan", required=True)
    up.add_argument("--api", required=True)
    up.add_argument("--token", default=os.environ.get("HEMOSCAN_TOKEN", ""))
    up.add_argument("--sample-id", required=True)
    up.add_argument("--pseudonym", default="")
    up.add_argument("--microscope-id", default="MIC-01")
    up.add_argument("--all-fields", action="store_true", help="все принятые поля как один скан на сервере")
    args = p.parse_args(argv)

    if args.cmd == "upload":
        if not args.token:
            sys.exit("Нужен токен: --token или переменная HEMOSCAN_TOKEN")
        uploader = CaseUploader(args.api, args.token)
        try:
            if args.all_fields:
                scan = uploader.upload_all_fields(Spool(args.spool), args.scan, args.sample_id, args.pseudonym,
                                                  args.microscope_id)
                print(f"Отправлено, скан {scan}: каждое поле — отдельный кейс, статус скана — по всем полям")
                return 0
            case_id = uploader.upload_scan(Spool(args.spool), args.scan, args.sample_id, args.pseudonym,
                                           args.microscope_id)
        except UploadError as e:
            print(f"Не отправлено: {e}")
            return 1
        print(f"Отправлено, кейс {case_id}")
        return 0

    robot, camera, calib = _hardware(args)
    if args.cmd == "serve":
        from .bench import Bench, SmearAnalyzer, start_beacon
        from .server import DeckService, serve

        service = DeckService(robot, camera, Spool(args.spool), calib, args.device_id, simulated=args.sim)
        analyzer = SmearAnalyzer(args.analyzer) if os.path.exists(args.analyzer) else None
        bench = Bench(analyzer)
        try:
            httpd = serve(service, args.host, args.listen, args.key, args.allow_origin, bench, args.device_key)
        except ValueError as e:
            sys.exit(f"Не запущено: {e}")
        if args.device_key and not args.no_beacon:
            start_beacon(args.listen)
        print(f"Кибердек слушает http://{args.host}:{args.listen} (разрешены: {', '.join(args.allow_origin)}); "
              f"стенд: {'включён' if args.device_key else 'выключен'}, анализ: {'есть' if analyzer else 'нет'}",
              flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    try:
        if args.cmd == "state":
            s = robot.state()
            print(f"Состояние: {s.state}, ноль найден: {s.homed}, позиция: {s.pos}, "
                  f"аварийный стоп: {s.estop}, концевики: {s.switches}, ошибка: {s.fault or '—'}")
        elif args.cmd == "home":
            print(f"Ноль найден, позиция {robot.home()}")
        elif args.cmd == "selftest":
            print(repeatability(robot, camera, tuple(args.point), args.cycles, calib.um_per_px).text())
        elif args.cmd == "focus":
            robot.home()
            x, y, z = args.xyz
            r = autofocus(robot, camera, x, y, z, FocusConfig())
            print(f"Фокус: z={r.z}, резкость {r.score:.1f}, {'OK' if r.ok else 'НЕТ: ' + r.reason}, "
                  f"кадров в поиске: {len(r.curve)}")
        elif args.cmd == "scan":
            spool = Spool(args.spool)
            scanner = Scanner(robot, camera, spool, calib)
            cfg = ScanConfig(origin=tuple(args.origin), area_um=tuple(args.area), max_fields=args.fields, z_start=args.z)
            rule = (StopRule(target_half_width=args.half_width, detect_prevalence=args.detect, min_fields=args.min_fields)
                    if args.smart_stop else None)
            if rule:
                print(rule.describe())
            s = scanner.run(cfg, rule=rule, on_field=lambda s: s.captured and print(
                f"  поле {s.captured}/{s.planned}: принято {s.accepted}"
                + (f", лейкоцитов {s.wbc_counted}/{s.wbc_target}" if s.wbc_target else "")))
            print(f"Скан {s.scan_id}: {s.status}, полей {s.captured}, принято {s.accepted}, "
                  f"отбраковано {s.rejected}, время {s.seconds} с" + (f", ошибка {s.error}" if s.error else ""))
            if rule:
                reached = s.stop_reason == "target_reached"
                print(f"Лейкоцитов {s.wbc_counted} из {s.wbc_target}: "
                      + ("цель достигнута." if reached else f"цель не достигнута, нужно ещё {max(0, s.wbc_target - s.wbc_counted)}; расширьте площадь."))
            print(f"Кадры: {spool.root / s.scan_id}")
    except RobotError as e:
        print(f"Робот: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
