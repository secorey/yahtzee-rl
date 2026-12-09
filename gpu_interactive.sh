#!/bin/bash

salloc -G 1 -n 1 --mem=2G -p mit_normal_gpu --account=mit_amf_standard_gpu --qos=mit_amf_standard_gpu -t 120
