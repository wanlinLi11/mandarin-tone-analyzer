# Notes for README

## Syllable boundary: automatic split evaluation (2026-12-10)

Method: split la-ma at the intensity dip (1000-5000 Hz band, 30-70% window),
shifted 38 ms earlier (own choice, calibrated on the native recording). 
Compared with hand-checked boundaries (Praat). 

| test | n | median | std | within ±50 ms | 
| --- | --- | --- | --- | --- | 
| before filter fix (native) | 80 | +8 ms | 104 ms | low | 
| native, filter fixed (calibration set) | 80 | +38 ms (before shift) | 19 ms | almost all | 
| errors set (held out) | 74 | +11 ms | 65 ms | 64% (47/74) | 

Conclusion: not reliable enough to skip the check on new speech. 
v1 = automatic draft + quick human check in Praat. 
Forced alignment (MFA) = future work. 

