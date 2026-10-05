"""HemoScan CyberDeck agent.

Runs on the Raspberry Pi 5 CyberDeck next to the microscope. It drives the
stage robot (ESP32 firmware in ``hardware/robot``) over USB, captures fields
with the microscope camera, focuses, scans the smear, checks every frame,
keeps a local spool that survives network loss and hands the result to the
HemoScan server. It never analyses cells: the models stay on the server.

Every hardware piece has a simulator (``hemoscan_edge.sim``) so the whole
chain runs and is tested on a PC without a robot or a camera.
"""

__version__ = "0.1.0"
