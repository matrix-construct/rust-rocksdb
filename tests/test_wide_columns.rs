mod util;

use std::{iter::empty, time::Duration};

use rust_rocksdb::{
    AsColumnFamilyRef, DB, Entity, EntityResults, Error, KeyOrder, Options, ReadOptions,
    WideColumn, WriteBatch,
};
use util::{DBPath, assert_send_sync};

const COLUMN_FAMILIES: [&str; 2] = ["default", "other"];

#[test]
fn entity_round_trip() {
    let path = DBPath::new("entity_round_trip");
    let expected = [col(b"", b""), col(b"\0\xff", b"\xff\0"), col(b"z", b"last")];

    {
        let db = open(&path);
        let cf = db.cf_handle("default").unwrap();
        let defaults = ReadOptions::default();
        let mut results = EntityResults::new(); // entity-read out-param
        let plain = [col(b"", b"value")];
        let reads: [(&[u8], Option<&[WideColumn<'_>]>); 4] = [
            (b"\0key", Some(&expected)),
            (b"missing", None),
            (b"empty", Some(&[])),
            (b"plain", Some(&plain)),
        ];

        write(&db, |batch| {
            batch
                .put_entity_cf(&cf, b"\0key", &[expected[2], expected[0], expected[1]])
                .unwrap();

            batch.put_entity_cf(&cf, b"empty", &[]).unwrap();
            batch.put(b"plain", b"value");
        })
        .unwrap();

        for (key, want) in reads {
            let entity = db
                .get_entity_cf_opt(&cf, key, &defaults, &mut results)
                .unwrap();

            assert_eq!(entity, want, "{key:?}");
        }

        assert_eq!(db.get(b"\0key").unwrap().unwrap(), b"");

        let invalid = read_options(|readopts| readopts.set_timestamp(b"invalid"));
        let entity = db.get_entity_cf_opt(&cf, b"\0key", &invalid, &mut results);

        assert!(entity.is_err());
        db.flush().unwrap();
    }

    let db = open(&path);
    let cf = db.cf_handle("default").unwrap();
    let mut results = EntityResults::new(); // entity-read out-param
    let entity = db
        .get_entity_cf_opt(&cf, b"\0key", &ReadOptions::default(), &mut results)
        .unwrap();

    assert_eq!(entity, Some(expected.as_slice()));
}

#[test]
fn entity_group_batch() {
    let path = DBPath::new("entity_group_batch");
    let db = open(&path);
    let [default, other] = handles(&db);
    let key = b"key";

    write(&db, |batch| {
        batch
            .put_entity_cf(&default, key, &[col(b"a", b"first")])
            .unwrap();

        batch
            .put_entity_cf(&other, key, &[col(b"b", b"second")])
            .unwrap();

        batch.put(b"ordinary", b"ordinary");
    })
    .unwrap();

    write(&db, |batch| {
        batch
            .put_entity_cf(&default, key, &[col(b"c", b"replacement")])
            .unwrap();
    })
    .unwrap();

    let mut results = EntityResults::new(); // entity-read out-param

    db.multi_get_entity_multi_cf_opt(
        [(&default, key), (&other, key)],
        KeyOrder::Unsorted,
        &ReadOptions::default(),
        &mut results,
    );

    let replaced = results.get(0).unwrap().unwrap();
    let kept = results.get(1).unwrap().unwrap();

    assert_eq!(replaced, Some([col(b"c", b"replacement")].as_slice()));
    assert_eq!(kept, Some([col(b"b", b"second")].as_slice()));
    assert_eq!(db.get(b"ordinary").unwrap().unwrap(), b"ordinary");
}

#[test]
fn entity_multiget() {
    let path = DBPath::new("entity_multiget");
    let db = open(&path);
    let [default, other] = handles(&db);
    let columns_a: &[WideColumn<'_>] = &[col(b"x", b"A")];
    let columns_b: &[WideColumn<'_>] = &[col(b"x", b"B")];
    let defaults = ReadOptions::default();
    let mut results = EntityResults::new(); // entity-read out-param

    write(&db, |batch| {
        batch.put_entity_cf(&default, b"a", columns_a).unwrap();
        batch.put_entity_cf(&other, b"b", columns_b).unwrap();
    })
    .unwrap();

    db.multi_get_entity_cf_opt(
        &default,
        [b"missing".as_slice(), b"a", b"a"],
        KeyOrder::Unsorted,
        &defaults,
        &mut results,
    );

    assert_eq!(results.iter().len(), 3);
    assert_eq!(entities(&results), [None, Some(columns_a), Some(columns_a)]);

    db.multi_get_entity_cf_opt(
        &default,
        [b"a".as_slice(), b"missing"],
        KeyOrder::Sorted,
        &defaults,
        &mut results,
    );

    assert_eq!(results.get(0).unwrap().unwrap(), Some(columns_a));
    assert_eq!(results.get(1).unwrap().unwrap(), None);

    db.multi_get_entity_multi_cf_opt(
        [(&other, b"b"), (&default, b"a"), (&other, b"a")],
        KeyOrder::Unsorted,
        &defaults,
        &mut results,
    );

    assert_eq!(entities(&results), [Some(columns_b), Some(columns_a), None]);

    db.multi_get_entity_cf_opt(
        &default,
        [b"a"],
        KeyOrder::Unsorted,
        &defaults,
        &mut results,
    );

    assert_eq!(results.len(), 1);
    assert!(results.get(1).is_none());
    assert_eq!(results.get(0).unwrap().unwrap(), Some(columns_a));

    let no_keys = empty::<&[u8]>();

    db.multi_get_entity_cf_opt(
        &default,
        no_keys,
        KeyOrder::Unsorted,
        &defaults,
        &mut results,
    );

    assert!(results.is_empty());

    let expired = read_options(|readopts| readopts.set_deadline(1));

    db.multi_get_entity_cf_opt(&default, [b"a"], KeyOrder::Unsorted, &expired, &mut results);

    assert!(results.get(0).unwrap().is_err());

    let invalid = read_options(|readopts| readopts.set_timestamp(b"invalid"));
    let pairs = [(&default, b"a")];

    db.multi_get_entity_multi_cf_opt(pairs, KeyOrder::Unsorted, &invalid, &mut results);

    assert!(results.get(0).unwrap().is_err());
}

#[test]
fn entity_results_reuse() {
    let path = DBPath::new("entity_results_reuse");
    let db = open(&path);
    let [default, _] = handles(&db);
    let columns: &[WideColumn<'_>] = &[col(b"x", b"flushed")];
    let defaults = ReadOptions::default();
    let mut results = EntityResults::new(); // entity-read out-param
    let unsorted = KeyOrder::Unsorted;

    db.multi_get_entity_cf_opt(&default, [b"key"], unsorted, &defaults, &mut results);

    assert_eq!(results.get(0).unwrap().unwrap(), None);

    write(&db, |batch| {
        batch.put_entity_cf(&default, b"key", columns).unwrap();
    })
    .unwrap();

    db.flush().unwrap();
    db.multi_get_entity_cf_opt(&default, [b"key"], unsorted, &defaults, &mut results);

    assert_eq!(results.get(0).unwrap().unwrap(), Some(columns));

    db.multi_get_entity_multi_cf_opt([(&default, b"gone")], unsorted, &defaults, &mut results);

    assert_eq!(results.get(0).unwrap().unwrap(), None);

    db.multi_get_entity_multi_cf_opt([(&default, b"key")], unsorted, &defaults, &mut results);

    assert_eq!(results.get(0).unwrap().unwrap(), Some(columns));

    let keys = [b"key".as_slice(), b"gone", b"key"];
    let wide = [Some(columns), None, Some(columns)];

    db.multi_get_entity_cf_opt(&default, keys, unsorted, &defaults, &mut results);

    assert_eq!(entities(&results), wide);

    db.get_entity_cf_opt(&default, b"gone", &defaults, &mut results)
        .unwrap();

    db.multi_get_entity_cf_opt(&default, keys, unsorted, &defaults, &mut results);

    assert_eq!(entities(&results), wide);
}

#[test]
fn entity_iterators() {
    let path = DBPath::new("entity_iterators");
    let db = open(&path);
    let [default, other] = handles(&db);
    let defaults = ReadOptions::default();

    write(&db, |batch| {
        batch
            .put_entity_cf(&default, b"a", &[col(b"", b"default"), col(b"x", b"first")])
            .unwrap();

        batch
            .put_entity_cf(&other, b"a", &[col(b"x", b"second"), col(b"y", b"extra")])
            .unwrap();

        batch.put_cf(&other, b"z", b"plain");
    })
    .unwrap();

    let mut ordinary = db.raw_iterator_cf(&default); // moves take &mut self

    assert!(ordinary.columns().is_none());
    ordinary.seek_to_first();

    let columns = ordinary.columns().unwrap();

    assert_eq!(columns.len(), 2);
    assert_eq!(columns[1], col(b"x", b"first"));
    ordinary.next();
    assert!(ordinary.columns().is_none());
    ordinary.status().unwrap();

    let families = [&default, &other];
    let mut coalesced = db.coalescing_iterator_opt(families, defaults); // moves take &mut self
    let first = Some(b"a".as_slice());
    let last = Some(b"z".as_slice());
    let merged = [
        col(b"", b"default"),
        col(b"x", b"second"),
        col(b"y", b"extra"),
    ];

    coalesced.seek_to_first();
    assert_eq!(coalesced.key(), first);
    assert_eq!(coalesced.columns().unwrap(), merged);
    coalesced.next();
    assert_eq!(coalesced.key(), last);
    assert_eq!(coalesced.columns().unwrap(), [col(b"", b"plain")]);
    coalesced.next();
    assert!(!coalesced.valid());
    assert!(coalesced.columns().is_none());
    coalesced.status().unwrap();
    coalesced.seek_to_last();
    coalesced.prev();
    assert_eq!(coalesced.key(), first);
    coalesced.seek(b"b");
    assert_eq!(coalesced.key(), last);
    coalesced.seek_for_prev(b"b");
    assert_eq!(coalesced.key(), first);
}

#[test]
fn entity_write_errors() {
    let path = DBPath::new("entity_write_errors");
    let db = open(&path);
    let [default, other] = handles(&db);
    let key = b"key";
    let kept: &[WideColumn<'_>] = &[col(b"ok", b"kept")];

    write(&db, |batch| {
        let bad = [col(b"same", b"1"), col(b"same", b"2")];

        assert!(batch.put_entity_cf(&default, b"bad", &bad).is_err());
        assert!(batch.is_empty());
        batch.put_entity_cf(&default, key, kept).unwrap();
        assert!(batch.put_entity_cf(&other, key, &bad).is_err());
        assert_eq!(batch.len(), 1);
    })
    .unwrap();

    let mut results = EntityResults::new(); // entity-read out-param

    db.multi_get_entity_multi_cf_opt(
        [(&default, key), (&other, key)],
        KeyOrder::Unsorted,
        &ReadOptions::default(),
        &mut results,
    );

    assert_eq!(results.get(0).unwrap().unwrap(), Some(kept));
    assert_eq!(results.get(1).unwrap().unwrap(), None);
}

#[test]
fn entity_ttl() {
    let path = DBPath::new("entity_ttl");
    let ttl = Duration::from_secs(3600);
    let db = DB::open_cf_with_ttl(&options(), &path, COLUMN_FAMILIES, ttl).unwrap();
    let [default, _] = handles(&db);
    let defaults = ReadOptions::default();
    let mut results = EntityResults::new(); // entity-read out-param
    let suffixed = b"value".len() + size_of::<i32>();
    let written = write(&db, |batch| {
        batch
            .put_entity_cf(&default, b"entity", &[col(b"x", b"y")])
            .unwrap();
    });

    assert!(written.is_err());
    db.put(b"plain", b"value").unwrap();
    assert_eq!(db.get(b"plain").unwrap().unwrap(), b"value");

    let entity = db
        .get_entity_cf_opt(&default, b"plain", &defaults, &mut results)
        .unwrap()
        .unwrap();

    assert_eq!(entity[0].value().len(), suffixed);

    let mut ordinary = db.raw_iterator_cf(&default); // moves take &mut self

    ordinary.seek_to_first();
    assert_eq!(ordinary.columns(), Some([].as_slice()));

    let families = [&default];
    let mut coalesced = db.coalescing_iterator_opt(families, defaults); // moves take &mut self

    coalesced.seek_to_first();
    assert_eq!(coalesced.columns().unwrap()[0].value().len(), suffixed);
}

#[test]
fn entity_send_sync() {
    assert_send_sync::<EntityResults<'_>>();
    assert_send_sync::<WideColumn<'_>>();
}

fn col<'a>(name: &'a [u8], value: &'a [u8]) -> WideColumn<'a> {
    WideColumn::new(name, value)
}

fn open(path: &DBPath) -> DB {
    DB::open_cf(&options(), path, COLUMN_FAMILIES).unwrap()
}

fn options() -> Options {
    let mut options = Options::default();

    options.create_if_missing(true);
    options.create_missing_column_families(true);
    options
}

fn write(db: &DB, fill: impl FnOnce(&mut WriteBatch)) -> Result<(), Error> {
    let mut batch = WriteBatch::default();

    fill(&mut batch);
    db.write(&mut batch)
}

fn read_options(configure: impl FnOnce(&mut ReadOptions)) -> ReadOptions {
    let mut readopts = ReadOptions::default();

    configure(&mut readopts);
    readopts
}

fn handles(db: &DB) -> [impl AsColumnFamilyRef + '_; 2] {
    COLUMN_FAMILIES.map(|name| db.cf_handle(name).unwrap())
}

fn entities<'r>(results: &'r EntityResults<'_>) -> Vec<Entity<'r>> {
    results.iter().collect::<Result<_, _>>().unwrap()
}
