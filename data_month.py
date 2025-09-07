import torch
from holoviews.operation import threshold
from shapely.lib import centroid
from torch.utils.data import Dataset
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
import random
from scipy.spatial.distance import euclidean
from sklearn.cluster import KMeans
import pickle
import time
from multiprocessing import Pool, Lock

class LakeMonthlyDataset(Dataset):
    def __init__(self, data_dirs, cluster_dir, distance_file, random_seed):
        random.seed(random_seed)
        self.num_clusters = 9
        self.data_dirs = data_dirs
        self.sample_files = []

        # Collect all files from each provided directory
        for data_dir in self.data_dirs:
            self.sample_files.extend([os.path.join(data_dir, f) for f in os.listdir(data_dir)])

        # self.sample_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)]

        # Preload data
        self.data = {}
        self.metadata = {}
        self.lake_date_to_file = {} ## {lake_id: {month: {year: file}}}

        for file in self.sample_files:
            raw_data = pd.read_csv(file).iloc[:, 1:-4] # get rid of year and month info in csv

            if raw_data.shape[0] != 30:
                print(f"Skipping file: {file} (Row count: {raw_data.shape[0]})")
                continue
            
            y_data_epi = raw_data['obs_epi']
            y_data_hyp = raw_data['obs_hyp']
            y_data_epi[np.isnan(y_data_epi)] = -11
            y_data_hyp[np.isnan(y_data_hyp)] = -11
            
            data = raw_data.drop(['obs_epi', 'obs_hyp', 'filled_obs_epi', 'filled_obs_hyp'], axis=1)

            self.data[file] = {
                'x': data,
                'y_epi': y_data_epi,
                'y_hyp': y_data_hyp
            }

            # Extract lake ID, year, and month from the filename
            parts = os.path.basename(file).split('_')
            lake_id = parts[-3].replace('.csv', '')
            year = int(parts[-2].replace('.csv', ''))
            month = int(parts[-1].replace('.csv', ''))
            self.metadata[file] = {'lake_id': lake_id, 'year': year, 'month': month}
            if lake_id not in self.lake_date_to_file:
                self.lake_date_to_file[lake_id] = {month: {year: file}}
            else:
                if month not in self.lake_date_to_file[lake_id]:
                    self.lake_date_to_file[lake_id][month] = {year: file}
                else:
                    if year in self.lake_date_to_file[lake_id][month]:
                        raise ValueError(f"Duplicate file for lake_id: {lake_id}, year: {year}, month: {month}")
                    else:
                        self.lake_date_to_file[lake_id][month][year] = file

        # Load cluster and centroid distances from cluster CSV files
        self._load_clusters(cluster_dir)
        self.centroid_distances = pd.read_csv(distance_file)
        self._get_distance_matrix()

    def _load_clusters(self, cluster_dir):
        self.lake_to_cluster_map = {}
        self.cluster_to_lake_id_map = {}
        for cluster_file in os.listdir(cluster_dir):
            if cluster_file.startswith('cluster_'):
                cluster_path = os.path.join(cluster_dir, cluster_file)
                cluster_id = int(cluster_file.split('_')[-1].replace('.csv', ''))
                cluster_data = pd.read_csv(cluster_path)

                for _, row in cluster_data.iterrows():
                    try:
                        lake_id = row['nhdhr_id']
                    except KeyError:
                        print(f"KeyError for row: {row}")
                    lake_id = str(row['nhdhr_id']).strip() 
                    if lake_id.endswith('.0'):
                        lake_id = lake_id[:-2]
                    # print(f"lake_id: {lake_id}, type: {type(lake_id)}")
                    self.lake_to_cluster_map[lake_id] = cluster_id
                    if cluster_id not in self.cluster_to_lake_id_map:
                        self.cluster_to_lake_id_map[cluster_id] = []
                    self.cluster_to_lake_id_map[cluster_id].append(lake_id)
        # total_lake_ids = len(self.lake_to_cluster_map)
        # print(f'Total number of unique lake IDs in cluster assignments: {total_lake_ids}')

    def _get_distance_matrix(self):        
        # Get the unique clusters and create a mapping from cluster IDs to indices
        # clusters = sorted(set(self.centroid_distances['cluster_1']).union(set(self.centroid_distances['cluster_2'])))
        clusters = list(range(self.num_clusters))
        cluster_to_index = {cluster: idx for idx, cluster in enumerate(clusters)}
        num_clusters = len(clusters)
        # print(f"Number of unique clusters: {num_clusters}")

        distance_matrix = np.full((num_clusters, num_clusters), 0)

        # Fill in the distance matrix
        for _, row in self.centroid_distances.iterrows():
            cluster_1 = cluster_to_index[row['cluster_1']]
            cluster_2 = cluster_to_index[row['cluster_2']]
            distance = row['distance']
            distance_matrix[cluster_1, cluster_2] = distance
            distance_matrix[cluster_2, cluster_1] = distance  # Assuming the distance is symmetric

        # Create a matrix that contains the indices of clusters sorted by distance
        self.sorted_indices_matrix = np.argsort(distance_matrix, axis=1)
        # print(self.sorted_indices_matrix)

        # Retrieve the top 3 closest clusters for each cluster
        self.top_3_closest_clusters = {}
        self.middle_3_clusters = {}
        self.top_3_farthest_clusters = {}
        for cluster_idx, sorted_cluster_indices in enumerate(self.sorted_indices_matrix):
            self.top_3_closest = sorted_cluster_indices[:3]  # Get the top 3 closest clusters
            self.middle_3_closest = sorted_cluster_indices[3:-3]
            self.top_3_farthest = sorted_cluster_indices[-3:]
            self.top_3_closest_clusters[cluster_idx] = [idx for idx in self.top_3_closest]
            self.middle_3_clusters[cluster_idx] = [idx for idx in self.middle_3_closest]
            self.top_3_farthest_clusters[cluster_idx] = [idx for idx in self.top_3_farthest]
            # print(f"Cluster {cluster_idx}: Top 3 closest clusters: {self.top_3_closest_clusters[cluster_idx]}")
            # print(f"Cluster {cluster_idx}: Middle 3 clusters: {self.middle_3_clusters[cluster_idx]}")
            # print(f"Cluster {cluster_idx}: Top 3 farthest clusters: {self.top_3_farthest_clusters[cluster_idx]}")
        

    def _find_positive_pair(self, anchor_id, anchor_year, anchor_month):
        anchor_cluster = self.lake_to_cluster_map[anchor_id]
        closest_clusters = self.top_3_closest_clusters[anchor_cluster]

        # Try to find a positive pair in the closest clusters
        for cluster_id in closest_clusters:
            for lake_id in self.cluster_to_lake_id_map[cluster_id]:
                if anchor_month in self.lake_date_to_file[lake_id]:
                    # same lake
                    if lake_id == anchor_id:
                        # Same lake, different year, same month
                            for year in self.lake_date_to_file[lake_id][anchor_month]:
                                if year != anchor_year:
                                    # print("positive lake id: ", lake_id)
                                    return self.data[self.lake_date_to_file[lake_id][anchor_month][year]]
                    else:
                        # Different lake, same year, same month
                        if anchor_year in self.lake_date_to_file[lake_id][anchor_month]:
                            # print("positive lake id: ", lake_id)
                            return self.data[self.lake_date_to_file[lake_id][anchor_month][anchor_year]]

        raise ValueError("Positive pair not found")

    def _find_semi_positive_pair(self, anchor_id, anchor_year, anchor_month):
        anchor_cluster = self.lake_to_cluster_map[anchor_id]
        relatively_close_clusters = self.middle_3_clusters[anchor_cluster]

        # Try to find a semi-positive pair in the relatively close clusters
        for cluster_id in relatively_close_clusters:
            for lake_id in self.cluster_to_lake_id_map[cluster_id]:
                if lake_id != anchor_id:
                    # Different lake, different year, same month
                    if anchor_month in self.lake_date_to_file[lake_id]:
                        for year in self.lake_date_to_file[lake_id][anchor_month]:
                            if year != anchor_year:
                                # print("semi-positive lake id: ", lake_id)
                                return self.data[self.lake_date_to_file[lake_id][anchor_month][year]]
                else:
                    # Same lake, different year, different month
                    for month in self.lake_date_to_file[lake_id]:
                        if month != anchor_month:
                            for year in self.lake_date_to_file[lake_id][month]:
                                if year != anchor_year:
                                    # print("semi-positive lake id: ", lake_id)
                                    return self.data[self.lake_date_to_file[lake_id][month][year]]

        raise ValueError("Semi-positive pair not found")

    def _find_negative_pair(self, anchor_id, anchor_month):
        anchor_cluster = self.lake_to_cluster_map[anchor_id]
        farthest_clusters = self.top_3_farthest_clusters[anchor_cluster]

        # Try to find a negative pair in the farthest clusters
        spring_summer_months = {4, 5, 6, 7, 8}
        for cluster_id in farthest_clusters:
            for lake_id in self.cluster_to_lake_id_map[cluster_id]:
                # different lake
                if lake_id != anchor_id:
                    if anchor_month in spring_summer_months:
                        # Anchor month is in spring/summer, negative should not be in spring/summer
                        for month in self.lake_date_to_file[lake_id]:
                            if month not in spring_summer_months:
                                for year in self.lake_date_to_file[lake_id][month]:
                                    # print("negative lake id: ", lake_id)
                                    return self.data[self.lake_date_to_file[lake_id][month][year]]
                    else:
                        # Anchor month is not in spring/summer, negative should be in spring/summer
                        for month in self.lake_date_to_file[lake_id]:
                            if month in spring_summer_months:
                                for year in self.lake_date_to_file[lake_id][month]:
                                    # print("negative lake id: ", lake_id)
                                    return self.data[self.lake_date_to_file[lake_id][month][year]]

        raise ValueError("Negative pair not found")

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, idx):
            sample_file = self.sample_files[idx]
            month_data = self.data[sample_file]

            # Anchor
            anchor_features = month_data['x'].values.astype(np.float32)
            anchor_obs_epi = month_data['y_epi'].values.astype(np.float32)
            anchor_obs_hyp = month_data['y_hyp'].values.astype(np.float32)
            anchor_features = torch.tensor(anchor_features, dtype=torch.float32)
            anchor_obs_epi = torch.tensor(anchor_obs_epi, dtype=torch.float32)
            anchor_obs_hyp = torch.tensor(anchor_obs_hyp, dtype=torch.float32)

            lake_id = self.metadata[sample_file]['lake_id']
            year = self.metadata[sample_file]['year']
            month = self.metadata[sample_file]['month']
            
            # Positive
            positive = self._find_positive_pair(lake_id, year, month)
            positive_features = positive['x'].values.astype(np.float32)
            positive_obs_epi = positive['y_epi'].values.astype(np.float32)
            positive_obs_hyp = positive['y_hyp'].values.astype(np.float32)
            positive_features = torch.tensor(positive_features, dtype=torch.float32)
            positive_obs_epi = torch.tensor(positive_obs_epi, dtype=torch.float32)
            positive_obs_hyp = torch.tensor(positive_obs_hyp, dtype=torch.float32)

            # Semi-positive
            semi_positive = self._find_semi_positive_pair(lake_id, year, month)
            semi_positive_features = semi_positive['x'].values.astype(np.float32)
            semi_positive_obs_epi = semi_positive['y_epi'].values.astype(np.float32)
            semi_positive_obs_hyp = semi_positive['y_hyp'].values.astype(np.float32)
            semi_positive_features = torch.tensor(semi_positive_features, dtype=torch.float32)
            semi_positive_obs_epi = torch.tensor(semi_positive_obs_epi, dtype=torch.float32)
            semi_positive_obs_hyp = torch.tensor(semi_positive_obs_hyp, dtype=torch.float32)

            # Negative
            negative = self._find_negative_pair(lake_id, month)
            negative_features = negative['x'].values.astype(np.float32)
            negative_obs_epi = negative['y_epi'].values.astype(np.float32)
            negative_obs_hyp = negative['y_hyp'].values.astype(np.float32)
            negative_features = torch.tensor(negative_features, dtype=torch.float32)
            negative_obs_epi = torch.tensor(negative_obs_epi, dtype=torch.float32)
            negative_obs_hyp = torch.tensor(negative_obs_hyp, dtype=torch.float32)

            # Return all data
            return {
                'anchor': (anchor_features, anchor_obs_epi, anchor_obs_hyp, lake_id, year, month),
                'positive': (positive_features, positive_obs_epi, positive_obs_hyp),
                'semi_positive': (semi_positive_features, semi_positive_obs_epi, semi_positive_obs_hyp),
                'negative': (negative_features, negative_obs_epi, negative_obs_hyp)
                }
        


class AbnormalMonthDataset(Dataset):
    def __init__(self, x, y, similarity, lakeid, year, month):
        """
        Custom PyTorch Dataset for training and testing.

        Args:
            x (torch.Tensor): Input features.
            y_epi (torch.Tensor): Target values for epi.
            y_hyp (torch.Tensor): Target values for hyp.
        """
        self.x = x
        self.y = y
        self.similarity = similarity
        self.lakeid = lakeid
        self.year = year
        self.month = month

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        # print("idx: ", idx)
        # print("self.lakeid: ", self.lakeid)
        # print("lakeid type: ", type(self.lakeid))
        # print("self.lakeid[idx]: ", self.lakeid[idx])
        # print("lakeid type: ", type(self.lakeid[idx]))
        # print("lakeid type: ", type(self.lakeid))
        # print("self.year: ", self.year)
        # print("year type: ", type(self.year))
        # print("self.month: ", self.month)
        # print("month type: ", type(self.month))
        return self.x[idx], self.y[idx], self.similarity[idx], self.lakeid[idx], self.year[idx], self.month[idx]
    


# class DiscriminatorDataset(Dataset):
#     def __init__(self, df):
#         self.inputs = torch.tensor(df.drop(columns=["Label"]).values, dtype=torch.float32)
#         self.labels = torch.tensor(df["Label"].values, dtype=torch.float32)

#     def __len__(self):
#         return len(self.inputs)

#     def __getitem__(self, idx):
#         return self.inputs[idx], self.labels[idx]



class DiscriminatorDataset(Dataset):
    def __init__(self, df, seq_length=30):
        num_samples = len(df) // seq_length

        # Slice together to ensure matching sequence lengths
        features = df.drop(columns=["Label"]).values[:num_samples * seq_length]
        labels = df["Label"].values[:num_samples * seq_length]

        self.inputs = torch.tensor(features, dtype=torch.float32).reshape(num_samples, seq_length, -1)
        self.labels = torch.tensor(labels, dtype=torch.float32).reshape(num_samples, seq_length, 1)

        # print(f"Dataset Inputs Shape: {self.inputs.shape}")  # Should match labels
        # print(f"Dataset Labels Shape: {self.labels.shape}")  # Should match inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx]
