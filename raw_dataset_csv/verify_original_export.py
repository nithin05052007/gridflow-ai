"""Read back every exported session and compare its CSV field strings to source."""
import csv, gzip, io, json, time
from pathlib import Path

folder = Path(__file__).resolve().parent
report = json.loads((folder / 'export_manifest.json').read_text())
root = Path(report['source_root'])
total = 0
started = time.time()
with Path(report['output']).open('rb') as output, (folder / 'source_file_row_counts.csv').open(newline='', encoding='utf-8') as manifest:
    columns = next(csv.reader([output.readline().decode('utf-8')]))
    assert columns == report['original_columns'] + ['source_file']
    for i, record in enumerate(csv.DictReader(manifest), 1):
        source = record['source_file']
        with gzip.open(root / source, 'rb') as stream:
            names = next(csv.reader([stream.readline().decode('utf-8-sig')]))
            raw = stream.read()
        count = int(record['original_data_rows'])
        assert count == int(record['exported_data_rows'])
        if names == columns[:-1] and b'"' not in raw and b'\r' not in raw and b'\n\n' not in raw:
            assert count == raw.count(b'\n') + bool(raw and not raw.endswith(b'\n'))
            suffix = b',' + source.encode() + b'\n'
            expected = (raw if raw.endswith(b'\n') or not raw else raw + b'\n').replace(b'\n', suffix)
            actual = output.read(len(expected))
            assert actual == expected, source
        else:
            # Source fields are compared as strings, including empty fields and precision.
            rows = list(csv.reader(io.StringIO(raw.decode('utf-8'), newline='')))
            assert len(rows) == count
            buffer = io.StringIO(newline='')
            writer = csv.writer(buffer)
            for row in rows:
                merged = [''] * len(columns)
                for name, value in zip(names, row):
                    merged[columns.index(name)] = value
                merged[-1] = source
                writer.writerow(merged)
            expected = buffer.getvalue().encode()
            assert output.read(len(expected)) == expected, source
        total += count
        if i % 10000 == 0:
            print(f'VERIFIED {i:,} source files; {total:,} rows; {time.time()-started:.0f}s', flush=True)
    assert not output.read(1), 'Unexpected extra data'
assert total == report['total_data_rows']
assert i == report['source_files']
verification = dict(status='passed', compared_source_files=i, compared_rows=total,
                    all_original_field_values_preserved=True, no_extra_or_missing_rows=True)
(folder / 'verification.json').write_text(json.dumps(verification, indent=2))
print(json.dumps(verification), flush=True)
