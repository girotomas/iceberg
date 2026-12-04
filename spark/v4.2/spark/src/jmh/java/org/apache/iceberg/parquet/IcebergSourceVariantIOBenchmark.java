/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
package org.apache.iceberg.parquet;

import static org.apache.iceberg.types.Types.NestedField.required;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.apache.hadoop.conf.Configuration;
import org.apache.iceberg.AppendFiles;
import org.apache.iceberg.DataFile;
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.PartitionSpec;
import org.apache.iceberg.Schema;
import org.apache.iceberg.Table;
import org.apache.iceberg.TableProperties;
import org.apache.iceberg.avro.Avro;
import org.apache.iceberg.data.GenericRecord;
import org.apache.iceberg.data.Record;
import org.apache.iceberg.data.parquet.GenericParquetWriter;
import org.apache.iceberg.hadoop.HadoopTables;
import org.apache.iceberg.io.DataWriter;
import org.apache.iceberg.io.OutputFile;
import org.apache.iceberg.relocated.com.google.common.base.Preconditions;
import org.apache.iceberg.relocated.com.google.common.collect.Maps;
import org.apache.iceberg.spark.SparkReadOptions;
import org.apache.iceberg.spark.source.IcebergSourceBenchmark;
import org.apache.iceberg.types.Types;
import org.apache.iceberg.variants.ShreddedObject;
import org.apache.iceberg.variants.ValueArray;
import org.apache.iceberg.variants.Variant;
import org.apache.iceberg.variants.VariantMetadata;
import org.apache.iceberg.variants.Variants;
import org.apache.parquet.column.statistics.IntStatistics;
import org.apache.parquet.column.statistics.Statistics;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.parquet.schema.Type;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Timeout;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.Blackhole;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * A benchmark that evaluates the performance of reading and filtering variant data through
 * Iceberg's Spark data source.
 *
 * <p>Each trial writes one table with the same data, as Avro, as unshredded Parquet or as Parquet
 * with the {@code nested} variant shredded. The table structure is:
 *
 * <pre>
 *   id: int64 :- unique per row
 *   category: int32 :- one of NUM_CATEGORIES values; rows are written clustered by category
 *   nested: variant (object)
 *       .idstr: string :- unique string per row
 *       .varid: int64  :- id
 *       .varcategory: int32 :- category
 *       .col4: string :- one of NUM_CATEGORIES strings, derived from category
 *   arr: variant (array, never shredded)
 *       [0]: int32 :- category
 *       [1]: int32 :- id % 20
 *       [2]: int32 :- id % 100
 *       [3]: int32 :- id % 50
 *       [4]: int32 :- id % 1000
 * </pre>
 *
 * <p>All data is written into a single file with several Parquet row groups, and Spark runs with
 * {@code local[1]}, so each scan is one serial task. Look for "Size of Table" in the output for the
 * file size of each format.
 *
 * <p>{@code vectorized} selects the Parquet reader through the {@code vectorization-enabled} read
 * option. It has no effect on Avro tables.
 *
 * <p>To run this benchmark for spark-4.2: <code>
 *   ./gradlew -DsparkVersions=4.2 :iceberg-spark:iceberg-spark-4.2_2.13:jmh
 *       -PjmhIncludeRegex=IcebergSourceVariantIOBenchmark
 *       -PjmhOutputPath=benchmark/iceberg-source-variant-io-benchmark-result.txt
 * </code>
 */
@Fork(1)
@Warmup(iterations = 5)
@Measurement(iterations = 5)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Timeout(time = 60, timeUnit = TimeUnit.MINUTES)
public class IcebergSourceVariantIOBenchmark extends IcebergSourceBenchmark {

  private static final Logger LOG = LoggerFactory.getLogger(IcebergSourceVariantIOBenchmark.class);

  private static final int NUM_FILES = 1;
  private static final int NUM_ROWS_PER_FILE = 100_000;
  // small enough to get several row groups per file for the row-group skipping benchmarks
  private static final int ROW_GROUP_SIZE = 1024 * 1024;
  private static final int NUM_CATEGORIES = 10;

  private static final String COL_ID = "id";
  private static final String COL_CATEGORY = "category";
  private static final String COL_NESTED = "nested";
  private static final String COL_ARR = "arr";

  // two views over the same table for the join benchmark
  private static final String TEMP_VIEW = "variant_table";
  private static final String TEMP_VIEW2 = "variant_table2";

  private static final Schema SCHEMA =
      new Schema(
          required(1, COL_ID, Types.LongType.get()),
          required(2, COL_CATEGORY, Types.IntegerType.get()),
          required(3, COL_NESTED, Types.VariantType.get()),
          required(4, COL_ARR, Types.VariantType.get()));

  private static final String VARIANT_GET_NESTED_CATEGORY =
      "variant_get(nested, '$.varcategory', 'int')";
  private static final String VARIANT_GET_NESTED_ID = "variant_get(nested, '$.varid', 'bigint')";
  private static final String VARIANT_GET_ARR_ELT0 = "variant_get(arr, '$[0]', 'int')";

  private static final String EQUALITY_CHECK = " = 1";
  private static final String FILTER_ON_CATEGORY = COL_CATEGORY + EQUALITY_CHECK;
  private static final String FILTER_ON_NESTED_CATEGORY =
      VARIANT_GET_NESTED_CATEGORY + EQUALITY_CHECK;
  private static final String FILTER_ON_ARR_ELT0 = VARIANT_GET_ARR_ELT0 + EQUALITY_CHECK;

  private static final ColumnPath SHREDDED_VARCATEGORY_PATH =
      ColumnPath.get(COL_NESTED, "typed_value", "varcategory", "typed_value");

  public enum TableType {
    Unshredded(FileFormat.PARQUET, false),
    Shredded(FileFormat.PARQUET, true),
    Avro(FileFormat.AVRO, false);

    private final FileFormat format;
    private final boolean shredded;

    TableType(FileFormat format, boolean shredded) {
      this.format = format;
      this.shredded = shredded;
    }
  }

  @Param({"Avro", "Unshredded", "Shredded"})
  private TableType tableType;

  @Param({"true", "false"})
  private boolean vectorized;

  // col4 values, indexed by category
  private String[] repeatedStrings;

  private VariantMetadata variantMetadata;
  private VariantShreddingFunction shredder;

  @Override
  protected Configuration initHadoopConf() {
    Configuration conf = new Configuration();
    conf.setBoolean("fs.file.checksum.verify", false);
    return conf;
  }

  @Override
  protected String sparkMaster() {
    return "local[1]";
  }

  // called from the superclass constructor, before the JMH parameters are set
  @Override
  protected Table initTable() {
    HadoopTables tables = new HadoopTables(hadoopConf());
    Map<String, String> properties = Maps.newHashMap();
    properties.put(TableProperties.FORMAT_VERSION, "3");
    properties.put(TableProperties.SPLIT_OPEN_FILE_COST, Integer.toString(128 * 1024 * 1024));
    // large split size keeps the single data file as one Spark task
    properties.put(TableProperties.SPLIT_SIZE, Integer.toString(512 * 1024 * 1024));
    properties.put(TableProperties.PARQUET_ROW_GROUP_SIZE_BYTES, Integer.toString(ROW_GROUP_SIZE));
    return tables.create(SCHEMA, PartitionSpec.unpartitioned(), properties, newTableLocation());
  }

  @Setup(Level.Trial)
  public void setupBenchmark() throws IOException {
    setupSpark();
    // one shuffle partition keeps the join benchmark on a single task
    spark().conf().set("spark.sql.shuffle.partitions", "1");

    // the shredded Parquet type is derived from one instance of the variant
    variantMetadata = Variants.metadata("idstr", "varid", "varcategory", "col4");
    Type shreddedType =
        ParquetVariantUtil.toParquetSchema(buildVariant(variantMetadata, 0, 0, "").value());
    shredder =
        tableType.shredded
            ? (fieldId, fieldName) -> COL_NESTED.equals(fieldName) ? shreddedType : null
            : (fieldId, fieldName) -> null;

    repeatedStrings = new String[NUM_CATEGORIES];
    for (int i = 0; i < NUM_CATEGORIES; i++) {
      repeatedStrings[i] = "Longer repeated string " + i;
    }

    LOG.info("Building table {}", tableType);
    long size =
        switch (tableType) {
          case Unshredded, Shredded -> appendParquetVariantData();
          case Avro -> appendAvroVariantData();
        };
    LOG.info("Size of Table {} : {}", tableType, String.format(Locale.ROOT, "%,d", size));

    Dataset<Row> ds = tableDataset();
    ds.createOrReplaceTempView(TEMP_VIEW);
    ds.createOrReplaceTempView(TEMP_VIEW2);
  }

  @TearDown
  public void tearDownBenchmark() throws IOException {
    tearDownSpark();
    cleanupFiles();
  }

  @Override
  protected FileFormat fileFormat() {
    return tableType.format;
  }

  private Dataset<Row> tableDataset() {
    return spark()
        .read()
        .format("iceberg")
        .option(SparkReadOptions.VECTORIZATION_ENABLED, Boolean.toString(vectorized))
        .load(table().location());
  }

  /** Reads all columns of the table. */
  @Benchmark
  public void count(Blackhole blackhole) {
    project(blackhole, "*");
  }

  /** Filters on the category column, which is outside the variant, and projects the id. */
  @Benchmark
  public void filterCatProjectID(Blackhole blackhole) {
    select(blackhole, COL_ID, FILTER_ON_CATEGORY);
  }

  @Benchmark
  public void filterCatProjectVarID(Blackhole blackhole) {
    select(blackhole, VARIANT_GET_NESTED_ID, FILTER_ON_CATEGORY);
  }

  @Benchmark
  public void projectID(Blackhole blackhole) {
    project(blackhole, COL_ID);
  }

  @Benchmark
  public void projectVarID(Blackhole blackhole) {
    project(blackhole, VARIANT_GET_NESTED_ID);
  }

  /**
   * Filters on a field within the variant through {@code variant_get()} and projects the id. This
   * shows whether the filter is pushed down or the whole variant is read before filtering.
   */
  @Benchmark
  public void filterVarcatProjectID(Blackhole blackhole) {
    select(blackhole, COL_ID, FILTER_ON_NESTED_CATEGORY);
  }

  @Benchmark
  public void filterCat(Blackhole blackhole) {
    select(blackhole, "*", FILTER_ON_CATEGORY);
  }

  @Benchmark
  public void filterVarCat(Blackhole blackhole) {
    select(blackhole, "*", FILTER_ON_NESTED_CATEGORY);
  }

  @Benchmark
  public void filterVarCatSetMembership(Blackhole blackhole) {
    select(blackhole, COL_ID, VARIANT_GET_NESTED_CATEGORY + " IN (1)");
  }

  @Benchmark
  public void filterVarCatSetNotInMembership(Blackhole blackhole) {
    selectEmptyResults(blackhole, COL_ID, VARIANT_GET_NESTED_CATEGORY + " IN (100, 400)");
  }

  @Benchmark
  public void filterVarCatSetNotInRange(Blackhole blackhole) {
    selectEmptyResults(blackhole, COL_ID, VARIANT_GET_NESTED_CATEGORY + " < 0");
  }

  @Benchmark
  public void projectVarCat(Blackhole blackhole) {
    project(blackhole, VARIANT_GET_NESTED_CATEGORY);
  }

  @Benchmark
  public void filterVarcatProjectVarID(Blackhole blackhole) {
    select(blackhole, VARIANT_GET_NESTED_ID, FILTER_ON_NESTED_CATEGORY);
  }

  /** Selects category 1 with a range predicate instead of an equality predicate. */
  @Benchmark
  public void filterVarcatProjectVarIDRanged(Blackhole blackhole) {
    select(
        blackhole,
        VARIANT_GET_NESTED_ID,
        VARIANT_GET_NESTED_CATEGORY + " > 0 and " + VARIANT_GET_NESTED_CATEGORY + " < 2");
  }

  /** The {@code arr} column is unshredded in all table types. */
  @Benchmark
  public void projectArrayCategory(Blackhole blackhole) {
    project(blackhole, VARIANT_GET_ARR_ELT0);
  }

  @Benchmark
  public void filterArrayCategoryProjectID(Blackhole blackhole) {
    select(blackhole, COL_ID, FILTER_ON_ARR_ELT0);
  }

  /** Evaluates {@code variant_get} on the same array element in the filter and the projection. */
  @Benchmark
  public void filterArray0ProjectArray0(Blackhole blackhole) {
    select(blackhole, VARIANT_GET_ARR_ELT0, FILTER_ON_ARR_ELT0);
  }

  /** Explodes the array variant into one row per element. */
  @Benchmark
  public void explodeArrayColumns(Blackhole blackhole) {
    sql(blackhole, "SELECT t.* FROM " + TEMP_VIEW + " AS table, LATERAL variant_explode(arr) AS t");
  }

  /** Self-joins the table on {@code arr[4]} (id % 1000) against {@code nested.varcategory}. */
  @Benchmark
  public void joinArrElt4OnVarcat(Blackhole blackhole) {
    sql(
        blackhole,
        "SELECT t1."
            + COL_ID
            + ", t2."
            + COL_ID
            + " FROM "
            + TEMP_VIEW
            + " t1 JOIN "
            + TEMP_VIEW2
            + " t2 ON "
            + "variant_get(t1.arr, '$[4]', 'int') = variant_get(t2.nested, '$.varcategory', 'int')");
  }

  private void project(Blackhole blackhole, String projection) {
    select(blackhole, projection, null);
  }

  private void select(Blackhole blackhole, String projection, String where) {
    sql(blackhole, toSql(projection, where));
  }

  private void selectEmptyResults(Blackhole blackhole, String projection, String where) {
    String query = toSql(projection, where);
    long count = count(query);
    Preconditions.checkState(
        count == 0,
        "Query %s on %s table returned %s rows, expected none",
        query,
        tableType,
        count);
    blackhole.consume(count);
  }

  // an empty result means that the query is broken, so it fails the benchmark
  private void sql(Blackhole blackhole, String query) {
    long count = count(query);
    Preconditions.checkState(count > 0, "Query %s on %s table returned no rows", query, tableType);
    blackhole.consume(count);
  }

  private long count(String query) {
    return spark().sql(query).queryExecution().toRdd().toJavaRDD().count();
  }

  private static String toSql(String projection, String where) {
    return "SELECT " + projection + " FROM " + TEMP_VIEW + (where != null ? " WHERE " + where : "");
  }

  private long appendParquetVariantData() throws IOException {
    long size = 0;
    AppendFiles append = table().newAppend();
    for (int fileNum = 0; fileNum < NUM_FILES; fileNum++) {
      DataFile dataFile = createOneParquetFile(fileNum);
      append.appendFile(dataFile);
      size += dataFile.fileSizeInBytes();
    }
    append.commit();
    return size;
  }

  private DataFile createOneParquetFile(int fileNum) throws IOException {
    OutputFile outputFile =
        table()
            .io()
            .newOutputFile(
                table()
                    .locationProvider()
                    .newDataLocation(String.format(Locale.ROOT, "data-%05d.parquet", fileNum)));

    // forTable() applies the row group size table property to the writer
    DataWriter<Record> writer =
        Parquet.writeData(outputFile)
            .forTable(table())
            .createWriterFunc(GenericParquetWriter::create)
            .variantShreddingFunc(shredder)
            .overwrite()
            .build();

    writeOneFile(writer, variantMetadata, fileNum);
    checkRowGroups(outputFile);
    return writer.toDataFile();
  }

  /**
   * Checks that the file has more than one row group, as the row-group skipping benchmarks are
   * meaningless otherwise, and that a shredded file has min/max stats for {@code varcategory} in
   * every row group.
   */
  private void checkRowGroups(OutputFile outputFile) throws IOException {
    try (ParquetFileReader reader =
        ParquetFileReader.open(ParquetIO.file(outputFile.toInputFile()))) {
      List<BlockMetaData> rowGroups = reader.getFooter().getBlocks();
      Preconditions.checkState(
          rowGroups.size() > 1,
          "Expected more than one row group in %s, found %s",
          outputFile.location(),
          rowGroups.size());

      int skippable = 0;
      for (BlockMetaData rowGroup : rowGroups) {
        Statistics<?> stats =
            rowGroup.getColumns().stream()
                .filter(chunk -> chunk.getPath().equals(SHREDDED_VARCATEGORY_PATH))
                .map(ColumnChunkMetaData::getStatistics)
                .findFirst()
                .orElse(null);
        boolean hasMinMax = stats instanceof IntStatistics && stats.hasNonNullValue();
        Preconditions.checkState(
            hasMinMax || !tableType.shredded,
            "Missing min/max stats for %s in a row group of %s",
            SHREDDED_VARCATEGORY_PATH,
            outputFile.location());
        if (hasMinMax) {
          IntStatistics intStats = (IntStatistics) stats;
          if (intStats.getMin() > 1 || intStats.getMax() < 1) {
            skippable++;
          }
        }
      }

      LOG.info(
          "{} table: {} row groups, {} can be skipped for varcategory = 1",
          tableType,
          rowGroups.size(),
          skippable);
    }
  }

  private long appendAvroVariantData() throws IOException {
    long size = 0;
    AppendFiles append = table().newAppend();
    for (int fileNum = 0; fileNum < NUM_FILES; fileNum++) {
      DataFile dataFile = createOneAvroFile(fileNum);
      append.appendFile(dataFile);
      size += dataFile.fileSizeInBytes();
    }
    append.commit();
    return size;
  }

  private DataFile createOneAvroFile(int fileNum) throws IOException {
    OutputFile outputFile =
        table()
            .io()
            .newOutputFile(
                table()
                    .locationProvider()
                    .newDataLocation(String.format(Locale.ROOT, "data-%05d.avro", fileNum)));

    DataWriter<Record> writer =
        Avro.writeData(outputFile)
            .forTable(table())
            .schema(SCHEMA)
            .createWriterFunc(org.apache.iceberg.data.avro.DataWriter::create)
            .overwrite()
            .withSpec(PartitionSpec.unpartitioned())
            .build();

    writeOneFile(writer, variantMetadata, fileNum);
    return writer.toDataFile();
  }

  /**
   * Writes the rows of one file and closes the writer. Rows are written clustered by category, so
   * each Parquet row group covers one or two categories. The Parquet files have 14 or 15 row
   * groups, and a filter on one category can skip 12 of the 14 row groups of the shredded file.
   *
   * @param fileNum used to make the ids of each file distinct
   */
  private void writeOneFile(DataWriter<Record> writer, VariantMetadata metadata, int fileNum)
      throws IOException {
    try (writer) {
      long id = fileNum * 10_000_000_000L;
      GenericRecord record = GenericRecord.create(SCHEMA);
      int rowsPerCategory = NUM_ROWS_PER_FILE / NUM_CATEGORIES;
      for (int category = 0; category < NUM_CATEGORIES; category++) {
        for (int j = 0; j < rowsPerCategory; j++) {
          id++;
          record.setField(COL_ID, id);
          record.setField(COL_CATEGORY, category);
          record.setField(
              COL_NESTED, buildVariant(metadata, id, category, repeatedStrings[category]));
          record.setField(COL_ARR, buildArrayVariant(id, category));
          writer.write(record);
        }
      }
    }
  }

  private static Variant buildVariant(
      VariantMetadata metadata, long id, int category, String col4) {
    ShreddedObject obj = Variants.object(metadata);
    obj.put("idstr", Variants.of("item_" + id));
    obj.put("varid", Variants.of(id));
    obj.put("varcategory", Variants.of(category));
    obj.put("col4", Variants.of(col4));
    return Variant.of(metadata, obj);
  }

  private static Variant buildArrayVariant(long id, int category) {
    ValueArray arr = Variants.array();
    arr.add(Variants.of(category));
    arr.add(Variants.of((int) (id % 20)));
    arr.add(Variants.of((int) (id % 100)));
    arr.add(Variants.of((int) (id % 50)));
    arr.add(Variants.of((int) (id % 1000)));
    return Variant.of(Variants.emptyMetadata(), arr);
  }
}
