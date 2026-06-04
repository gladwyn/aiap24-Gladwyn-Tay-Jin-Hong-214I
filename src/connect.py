# import sqlite to read db file
import sqlite3
import pandas as pd
import numpy as np
# data file sources
db_file = 'data/delivery.db'
# Create a SQL connection
conn = sqlite3.connect(db_file)
# Read the data into a DataFrame
# SQL query
query_feedback = "SELECT * FROM feedback"
query_delivery = "SELECT * FROM deliveries"
# Read the data into a DataFrame
df_feedback = pd.read_sql_query(query_feedback, conn)
df_delivery = pd.read_sql_query(query_delivery, conn)

conn.close()
