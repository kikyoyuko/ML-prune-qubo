# ML prune qubo

## track_ml

实验用到的数据是track_ml数据集，下载地址是：[TrackML Particle Tracking Challenge | Kaggle](https://www.kaggle.com/competitions/trackml-particle-identification/data)，可以下载train_sample.zip，其中包含100个event。这里将下载的数据放进train_100_events文件夹。关于qubo建模的代码主要来源是[hepqpr](https://github.com/derlin/hepqpr-qallse)在原代码的基础上做了一定的程序优化。

## 1-pt_dataset

选取10个event，通过hits与truth得到真实的doublets作为后续训练的正标签。

## 2-get_trainset

在前面得到真实doublets的正标签基础上加入约10倍的错误doublets作为负标签，得到分类器训练需要的训练集。

## 3-train

选取一些特征进行训练，得到筛选doublets的二分类模型。

## mlp_prune_qubo

这里选择的是浅层的mlp模型，后续是qubo建模与求解，以及最后的轨迹结果分析。
