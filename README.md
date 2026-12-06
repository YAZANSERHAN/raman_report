# Graphene Raman report

Drop WITec .wip files and get one PDF report, an Excel file with every fitted value, and the figures.
No AI and no external services: the same file always gives the same report.

What it does
- Lorentzian fits of Si, D, G and 2D, Si calibration, FWHM, intensity ratios
- Maps: only monolayer spectra are used; points on wrinkles, dirt or without graphene are left out
- Comparison of all samples on one G vs 2D plot (strain and hole doping), histograms and a table
- Optical layer maps from video images or video stitches, including wrinkle / thermal-expansion lines
- Repeated shots on the same point are kept once
- Sample: graphene on SiO2/Si (other materials and substrates later)

## Run online (Streamlit Community Cloud, free)

1. This repository must contain `app.py`, `raman_wip.py`, `requirements.txt` and `.streamlit/config.toml`.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create app > Deploy a public app from GitHub. Repository: this repo, Branch: `main`, Main file: `app.py`.
   App URL: choose a name, for example `graphene-raman-report`.
4. Advanced settings > Python version 3.11 > Save > Deploy. The first build takes a few minutes.

Updating: commit a new `raman_wip.py` or `app.py` to the repo; the app restarts with it.
A free app sleeps after 12 hours without visitors; the first visit after that wakes it up.

## Run on your own computer

    pip install -r requirements.txt
    streamlit run app.py

It opens at http://localhost:8501. Files never leave your computer.

## Command line (same report)

    python raman_wip.py file1.wip file2.wip -o results --authors "Name, Name" --affiliation "Technion" --names "Device 1,Device 2"

Options: `--methods` adds the methods and equations pages, `--no-singles 1,2` leaves out the single spectra
of files 1 and 2, `--no-maps` skips the area maps.

---
Developed by Yazan Sarhan, Technion. Contact: yazan.sarhan@campus.technion.ac.il
