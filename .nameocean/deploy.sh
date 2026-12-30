#!/bin/bash
set -e
cd /root/app
mkdir -p /root/quant-data
if [ ! -f /root/quant-data/ledger.json ]; then cp quant-system/paper/ledger.json /root/quant-data/ledger.json; fi
ln -sfn /root/quant-data/ledger.json quant-system/paper/ledger.json
touch /root/quant-data/paper.log; ln -sfn /root/quant-data/paper.log quant-system/paper/paper.log
pip3 install --no-cache-dir -q pandas numpy akshare requests || pip3 install --no-cache-dir pandas numpy akshare requests
python3 -c "import pandas, akshare; print('deps ok')"
