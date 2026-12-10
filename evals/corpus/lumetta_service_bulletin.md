# Lumetta Appliances — Aurora X2 Field Service & Spare Parts Bulletin

> Fictional technical service document paired with `aurora_x2_manual.md` for
> quantitative RAG retrieval evaluation (Vector-only vs. Hybrid RRF).

## 1. Authorized Replacement Parts Catalog (SKUs)

Technicians must order replacement components using the exact factory SKU below:

- **SKU `LM-BURR-54C`**: 54 mm conical ceramic burr set (rated lifetime: 1,200 kg of roasted coffee beans; torque spec: 4.5 Nm on carrier screws).
- **SKU `AQP-FLT-200`**: AquaPure ion-exchange water tank cartridge (2-pack, 50 L per cartridge, BPA-free housing).
- **SKU `DSC-250ML`**: Lumetta DescaleCare lactic-acid descaling solution (250 ml single-use bottle; never substitute vinegar or citric acid).
- **SKU `VLV-OPV-9B`**: Brass over-pressure expansion valve factory-calibrated to 9.0 bar (±0.2 bar) for the 0.45 L brew boiler.
- **SKU `GSK-GRP-58S`**: Food-grade platinum silicone brew-group seal ring (replace every 18 months or 2,500 shots).
- **SKU `PMP-VIB-15B`**: 15-bar Ulka-compatible vibratory water pump assembly (230 V, 48 W, thermal cutout at 120 °C).

## 2. Firmware Release History

### Firmware `FW-2.4.1b` (Released June 2025)
- Fixed a Bluetooth pairing timeout affecting Android 15 devices during initial Lumetta Brew onboarding.
- Reduced TasteLoop minimum rating threshold error when switching between two user profiles mid-week.
- Patched false-positive `E07` brew boiler overheat alerts triggered during rapid back-to-back Americano cycles.

### Firmware `FW-2.5.0-rc2` (Released October 2025)
- Added low-power Eco Standby mode (drops idle consumption from 14 W to 1.8 W after 20 minutes of inactivity).
- Introduced diagnostic telemetry code `S-402` for flow-meter impeller drift (>12% variance over 10 consecutive shots).
- Improved steam purge acoustics by ramping valve opening over 400 ms instead of instant actuation.

## 3. Advanced Bench Diagnostics (Service Codes)

Unlike consumer error codes (`E01`–`E11`), `S`-series codes appear only in Technician Menu (`Settings -> About -> Hold Serial Number for 5s`):

- **`S-401`**: Brew boiler NTC thermistor open circuit. Check harness connector `J14` on the main PCB; nominal resistance is 10 kOhm at 25 °C.
- **`S-402`**: Hall-effect flow-meter drift detected. Flush inlet line and inspect impeller magnet; replace sensor `FLW-HAL-09` if deviation exceeds 12%.
- **`S-409`**: Grinder motor current spike above 3.8 A for >600 ms. Typically caused by a stone in the bean hopper or seized burr carrier (`LM-BURR-54C`).
- **`S-415`**: Steam boiler solenoid coil resistance out of range (expected 1.1 kOhm to 1.3 kOhm).

## 4. Notas Técnicas para Assistência no Brasil (PT-BR)

A assistência autorizada Lumetta em Porto Alegre recomenda atenção especial aos seguintes procedimentos em campo:

- **Descalcificação preventiva**: Regiões com água dura devem utilizar a solução `DSC-250ML` a cada 160 ciclos. A válvula `VLV-OPV-9B` acumula calcário quando o ciclo de descalcificação é ignorado repetidamente.
- **Calibração do moedor**: Após substituir o conjunto de lâminas cerâmicas `LM-BURR-54C`, execute o ajuste de ponto zero no menu técnico antes de liberar a máquina ao cliente.
- **Tensão elétrica**: Ligar a Aurora X2 (220–240 V) em tomada de 127 V não queima o fusível imediatamente, mas impede o aquecimento da caldeira de vapor e registra subtensão `S-420` no log interno.

## 5. Return Merchandise Authorization (RMA) & Shipping Rules

Before shipping an Aurora X2 unit to the Porto Alegre service center:
1. Run the **Winterize / Drain Boilers** routine (`Settings -> Maintenance -> Empty Boilers`) so residual water cannot freeze or leak onto the PCB in transit.
2. Reinstall the orange transport clip under the drip tray (part `CLP-TRN-ORG`) to lock the brew unit sled during courier handling.
3. Pack only the main chassis and power cord; keep removable bean hopper lids and milk tubes at home unless specifically requested on the RMA ticket.
