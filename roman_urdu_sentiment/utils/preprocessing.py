
import pandas as pd
import re

def clean_text(review):
    review = str(review).lower()
    review = re.sub(r'http\S+|www\S+', '', review)
    review = re.sub(r'[^a-z0-9\s]', ' ', review)
    review = re.sub(r'\s+', ' ', review)
    return review.strip()

def prepare_dataset():
    df = pd.read_csv('data/darazreviews.csv')

    df = df[df['Spam(1) and Not Spam(0)'] == 0]

    df = df.dropna(subset=['Reviews', 'Sentiment'])
    df['Reviews'] = df['Reviews'].astype(str).str.strip()

    df = df[df['Reviews'] != '']
    df = df.drop_duplicates(subset=['Reviews'])

    df = df[['Reviews', 'Sentiment']].copy()
    df['Reviews'] = df['Reviews'].apply(clean_text)

    df = df[df['Reviews'] != '']

    df = df.rename(columns={
        'Reviews': 'review',
        'Sentiment': 'sentiment'
    })

    df.to_csv('data/cleaned_reviews.csv', index=False)

    print('Cleaned dataset saved successfully')
    print('Total reviews:', len(df))
    print('\nSentiment distribution:')
    print(df['sentiment'].value_counts())
    print('\nFirst five reviews:')
    print(df.head().to_string(index=False))

    return df
