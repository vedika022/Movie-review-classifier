import pandas as pd
from sklearn.model_selection import train_test_split

def split(path):
        # Load IMDb dataset
        df = pd.read_csv(path)

        # First split: 80% training, 20% remaining
        train_df, remaining_df = train_test_split(
            df,
            test_size=0.20,
            random_state=42,
            stratify=df["sentiment"]
        )

        # Second split: Divide remaining 20% equally
        val_df, test_df = train_test_split(
            remaining_df,
            test_size=0.50,
            random_state=42,
            stratify=remaining_df["sentiment"]
        )

        # # Save separate datasets
        # train_df.to_csv("data/train.csv", index=False)
        # val_df.to_csv("data/validation.csv", index=False)
        test_df.to_csv("data/processed/test.csv", index=False)

        print("Dataset splitting completed!")
        print("Training:", len(train_df))
        print("Validation:", len(val_df))
        print("Testing:", len(test_df))

        return train_df, val_df, test_df

# split('data\\cleaned\\movie_data_cleaned.csv')
