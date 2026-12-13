# FILE: bitstamp-ohlc-probe/README.md

# Bitstamp OHLC Probe

This project implements a probe to request and validate public Bitstamp BTC/USD OHLC (Open, High, Low, Close) data. It includes functionality to fetch OHLC data, process the response, and validate the integrity of the data received.

## Project Structure

```
bitstamp-ohlc-probe
├── src
│   └── bitstamp_probe.py       # Main functionality to fetch and validate OHLC data
├── tests
│   └── test_bitstamp_probe.py   # Unit tests for the OHLC data validation
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

## Installation

This project uses only the Python standard library, so no additional dependencies are required. You can clone the repository and navigate to the project directory.

## Usage

To run the OHLC probe, execute the following command:

```
python src/bitstamp_probe.py
```

## Running Tests

To run the unit tests, use the following command:

```
python -m unittest discover -s tests
```

This will execute all tests in the `tests` directory.

## Features

- Fetches OHLC data from Bitstamp for a specified time period.
- Validates the response for:
  - Timestamp alignment
  - Missing candles
  - Duplicate timestamps
  - Invalid OHLC relationships
  - Negative volume
- Reports observations based on the API response.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.