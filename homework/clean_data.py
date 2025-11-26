import nltk
import pandas as pd

def load_data(input_file):
    df = pd.read_csv(input_file)
    return df

def create_normalized_key(df):
    
    df = df.copy()
    
    df["key"] = df["raw_text"]
    
    df["key"] = df["key"].str.strip()
    
    df["key"] = df["key"].str.lower()
    
    df["key"] = df["key"].str.replace("-","")
    
    df["key"] = df["key"].str.translate(
        str.maketrans("", "", '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
    )
    
    df["key"] = df["key"].str.split()
    
    stemmer = nltk.stem.PorterStemmer()
    df["key"] = df["key"].apply(lambda x: [stemmer.stem(word) for word in x])
    
    df["key"] = df["key"].apply(lambda x: sorted(set(x)))
    
    df["key"] = df["key"].str.join(" ")
    
    return df

def save_data(df, output_file):
    
    df = df.copy()
    df = df[["raw_text", "cleaned_text"]]
    df.to_csv(output_file, index=False)

def generate_cleaned_text(df):
    
    keys = df.copy()
    
    keys = keys.sort_values(by = ["key","raw_text"], ascending = [True, True])
    
    keys = df.drop_duplicates(subset = "key", keep = "first")
    
    key_dict = dict(zip(keys["key"], keys["raw_text"]))
    
    df["cleaned_text"] = df["key"].map(key_dict)
    
    return df

def main(input_file, output_file):
    df = load_data(input_file)
    df = create_normalized_key(df)
    df = generate_cleaned_text(df)
    df.to_csv("files/test.csv", index=False)
    save_data(df, output_file)
    
if __name__ == "__main__":
    
    main(
        input_file="files/input.txt",
        output_file="files/output.txt"
    )
    
    