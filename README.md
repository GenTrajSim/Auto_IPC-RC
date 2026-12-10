# Auto_IPC-RC
[![Paper DOI](https://img.shields.io/badge/Paper_DOI-10.1038/s41567--026--03301--8-blue?style=plastic)](https://doi.org/10.1038/s41567-026-03301-8)
[![Data01 DOI](https://img.shields.io/badge/Data01_DOI-10.5281/zenodo.19326505-green)](https://doi.org/10.5281/zenodo.19326505)
[![Data02 DOI](https://img.shields.io/badge/Data02_DOI-10.5281/zenodo.19327735-green)](https://doi.org/10.5281/zenodo.19327735)

An atuoencoder architecture for mining reaction coordinate (or implicit physical characteristic )

### The updated new version featuring multi-head output (simultaneously generating PC1 and PC2) is now accessible via [autoipc-rc-successful-cases-20260720-clean](https://github.com/GenTrajSim/Auto_IPC-RC/tree/master/autoipc-rc-successful-cases-20260720-clean).

This repository contains codes and supplementary data supporting results of this paper:

[Evidence for the Generic Existence of Two Local Structures in Liquid Water](https://www.nature.com/articles/s41567-026-03301-8)

## ENVIRONMENT REQUIREMENTs
```bash
python == 3.11.0
tensorflow-gpu >= 2.4.0
numpy == 1.26.3
scipy == 1.12.0
pandas == 2.1.4
matplotlib == 3.8
```
## INSTALLATION GUIDE: N/A

## TRAINING PROCESS
In the ./Linear_*$alpha*/slop_*$phi*/ Path (i.e., Auto_IPC-RC/Linear_0.3/slope_455/), the "dp_LDL_simple_fhi47_100_linear.py" is the training main program. 
- *$alpha* and *$phi* Setting
```python
###  $alpha setting ###
#line 555 
loss_correlation = (tf.reduce_mean((correlation-0.3)**2) )
#line 556  
loss_spearman_cor = (tf.reduce_mean((spearman_cor-0.3)**2) ) 
```
```python
###  $phi setting ###
aa_loss1 = tf.reduce_mean( (k_cor - tf.math.tan(455.*pi/1000.0))**2 ) #line 564
```
- Executive command
```bash
python3 dp_LDL_simple_fhi47_100_linear.py
```
- Training output
In the ./Linear_*$alpha*/slop_*$phi*/log_simple_fhi47_100_linear Path, "test.log", "train.log" and "xe.log" are the outputs. And using "draw.py" can obtain the training process.

## TESTING 
In the ./Linear_*$alpha*/slop_*$phi*/ Path (i.e., Auto_IPC-RC/Linear_0.4/slope_490/), the "dp_LDL_simple_fhi47_100_linear_test_auto.py" is the testing main program. 
- Executive command
```bash
python dp_LDL_simple_fhi47_100_linear_test_auto.py 1800_188 0
```
Also can execute the auto_PT.pl or auto_PT2.pl in Auto_IPC-RC, e.g.,
```bash
perl auto_PT.pl
```
- Testing output
In the ./Linear_*$alpha*/slop_*$phi*/logtest/ Path, "xe.log" or "xe_1800_188.log"/"xe_1800_188.txt" (renamed by auto_PT/auto_PT2.pl) are the outputs.

## DATA SET
 - DATASET PATH
 ```text
├── Auto_IPC-RC/
└── dp_LDL/
 ```
The training data "*dp_LDL*" (~8 GB, for tip4p/ice *P-T-rho-potential* dataset) can be downloaded from the link within the article.


[Training-Dataset-PART01 (dp_LDL.z01): Evidence for the Generic Existence of Two Local Structures in Liquid Water](https://zenodo.org/records/19326505)

[Training-Dataset-PART02 (dp_LDL.z02): Evidence for the Generic Existence of Two Local Structures in Liquid Water](https://zenodo.org/records/19327735)
```
cat dp_LDL.z01 dp_LDL.z02 > dp_LDL.zip
unzip dp_LDL.zip
```
 - DATASET FORMAT
1. In the "new_coord" Path, each *$xx*.npy (i.e., 1.npy, 2.npy, ...) file represents the $xx step (i.e., 1.npy, 2.npy, ...) during the MD simulation.

$xx.npy shape: (300,30,4), where "300" is the total number of water molecules in a configuration, "30" is the max number of water molecules (oxygen atoms) in a local structure, and "4" refers to (*s(r)<sup>^</sup>, x<sup>^</sup>, y<sup>^</sup>, z<sup>^</sup>*)-the detail can read [End-to-end Symmetry Preserving Inter-atomic Potential Energy Model for Finite and Extended Systems](https://proceedings.neurips.cc/paper/2018/hash/e2ad76f2326fbc6b56a45a56c59fafdb-Abstract.html)

2. In the "box" Path, each *$xx*.npy (i.e., 1.npy, 2.npy, ...) file also represents the $xx step (i.e., 1.npy, 2.npy, ...) during the MD simulation. And these files correspond one by one to the files in the coord path.

*$xx*.npy shape: (9,) - (*time, boxx, boxy, boxz, temp, press, rho, pot, ent, pb*) for a configuration from *$xx* step - can read from boxdata.csv. Herein, our model only learn the *rho* and *pot* information for a configuration from *$xx* step.

Data correction: The 1800 bar, 190 K dataset in the Zenodo(https://zenodo.org/records/19327735?preview_file=Fig+Supplementary.zip, Fig Supplementary FigS1-6 1800bar190K) archive was mistakenly uploaded as a duplicate of the 1800 bar, 195 K dataset. The correct 1800 bar, 190 K data are now available in this repository as 1800bar190K.zip. Please use this file for the 1800 bar, 190 K condition.
