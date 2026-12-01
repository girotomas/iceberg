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

import static org.apache.iceberg.TableProperties.PARQUET_ROW_GROUP_SIZE_BYTES;
import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.math.BigDecimal;
import java.util.List;
import java.util.UUID;
import java.util.function.Consumer;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import org.apache.iceberg.Schema;
import org.apache.iceberg.data.GenericRecord;
import org.apache.iceberg.data.Record;
import org.apache.iceberg.data.parquet.InternalWriter;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.expressions.Expressions;
import org.apache.iceberg.expressions.UnboundTerm;
import org.apache.iceberg.inmemory.InMemoryOutputFile;
import org.apache.iceberg.io.FileAppender;
import org.apache.iceberg.io.OutputFile;
import org.apache.iceberg.relocated.com.google.common.collect.ImmutableList;
import org.apache.iceberg.relocated.com.google.common.collect.Lists;
import org.apache.iceberg.types.Types;
import org.apache.iceberg.variants.ShreddedObject;
import org.apache.iceberg.variants.ValueArray;
import org.apache.iceberg.variants.Variant;
import org.apache.iceberg.variants.VariantMetadata;
import org.apache.iceberg.variants.VariantValue;
import org.apache.iceberg.variants.Variants;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.parquet.schema.MessageType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

public class TestShreddedVariantRowGroupFilter {
  private static final Schema SCHEMA =
      new Schema(
          Types.NestedField.required(1, "id", Types.LongType.get()),
          Types.NestedField.optional(2, "var", Types.VariantType.get()));

  private static final VariantMetadata META =
      Variants.metadata("city", "price", "user", "name", "tags", "other");

  private static final UnboundTerm<String> CITY = Expressions.extract("var", "$.city", "string");
  private static final UnboundTerm<Integer> PRICE = Expressions.extract("var", "$.price", "int");
  private static final UnboundTerm<String> USER_NAME =
      Expressions.extract("var", "$.user.name", "string");
  private static final UnboundTerm<String> TAGS = Expressions.extract("var", "$.tags", "string");
  private static final UnboundTerm<Long> CITY_AS_LONG =
      Expressions.extract("var", "$.city", "long");

  @Test
  public void testNotShredded() throws IOException {
    WrittenFile file =
        write(
            null, variants(object("city", Variants.of("NYC")), object("city", Variants.of("NYC"))));

    assertThat(shouldRead(file, Expressions.equal(CITY, "NYC"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(CITY, "ZZZ"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.isNull(CITY))).containsOnly(true);
  }

  @Test
  public void testStringEquality() throws IOException {
    WrittenFile file =
        write(shredded("city", Variants.of("NYC")), variants(object("city", Variants.of("NYC"))));

    assertThat(shouldRead(file, Expressions.equal(CITY, "NYC"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(CITY, "AAA"))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.equal(CITY, "ZZZ"))).containsOnly(false);
  }

  @Test
  public void testStringRange() throws IOException {
    WrittenFile file =
        write(shredded("city", Variants.of("NYC")), variants(object("city", Variants.of("NYC"))));

    assertThat(shouldRead(file, Expressions.lessThan(CITY, "NYC"))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.lessThanOrEqual(CITY, "NYC"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.greaterThan(CITY, "AAA"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.greaterThan(CITY, "ZZZ"))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.greaterThanOrEqual(CITY, "ZZZ"))).containsOnly(false);
  }

  @Test
  public void testNumericRange() throws IOException {
    List<Variant> rows = Lists.newArrayList();
    for (int price = 10; price <= 20; price += 1) {
      rows.add(object("price", Variants.of(price)));
    }

    WrittenFile file = write(shredded("price", Variants.of(10)), rows);

    assertThat(shouldRead(file, Expressions.lessThan(PRICE, 5))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.lessThan(PRICE, 15))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.lessThanOrEqual(PRICE, 10))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.greaterThan(PRICE, 25))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.greaterThan(PRICE, 15))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.greaterThanOrEqual(PRICE, 20))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(PRICE, 12))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(PRICE, 30))).containsOnly(false);
  }

  @Test
  public void testNestedObject() throws IOException {
    ShreddedObject user = Variants.object(META);
    user.put("name", Variants.of("alice"));

    ShreddedObject row = Variants.object(META);
    row.put("user", user);

    ShreddedObject sampleUser = Variants.object(META);
    sampleUser.put("name", Variants.of("alice"));
    ShreddedObject sample = Variants.object(META);
    sample.put("user", sampleUser);

    WrittenFile file = write(shredded("user", sampleUser), variants(variant(row)));

    assertThat(shouldRead(file, Expressions.equal(USER_NAME, "alice"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(USER_NAME, "bob"))).containsOnly(false);
  }

  @Test
  public void testPartiallyShreddedParent() throws IOException {
    ShreddedObject sampleUser = Variants.object(META);
    sampleUser.put("name", Variants.of("alice"));

    // the parent object has a field that is not shredded, so it is stored in the parent's value
    ShreddedObject user = Variants.object(META);
    user.put("name", Variants.of("alice"));
    user.put("other", Variants.of(1));

    ShreddedObject row = Variants.object(META);
    row.put("user", user);

    WrittenFile file = write(shredded("user", sampleUser), variants(variant(row)));

    assertThat(shouldRead(file, Expressions.equal(USER_NAME, "alice"))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.equal(USER_NAME, "bob"))).containsOnly(false);
  }

  @Test
  public void testInPredicate() throws IOException {
    List<Variant> rows = Lists.newArrayList();
    for (int price = 10; price <= 20; price += 1) {
      rows.add(object("price", Variants.of(price)));
    }

    WrittenFile file = write(shredded("price", Variants.of(10)), rows);

    assertThat(shouldRead(file, Expressions.in(PRICE, 1, 2, 3))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.in(PRICE, 10, 11, 99))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.notIn(PRICE, 1, 2, 3))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.notEqual(PRICE, 12))).containsOnly(true);
  }

  @Test
  public void testNullPredicates() throws IOException {
    WrittenFile present =
        write(shredded("city", Variants.of("NYC")), variants(object("city", Variants.of("NYC"))));
    assertThat(shouldRead(present, Expressions.isNull(CITY))).containsOnly(false);
    assertThat(shouldRead(present, Expressions.notNull(CITY))).containsOnly(true);

    // an empty object does not have the field, so all shredded values are null
    WrittenFile missing =
        write(shredded("city", Variants.of("NYC")), variants(variant(Variants.object(META))));
    assertThat(shouldRead(missing, Expressions.isNull(CITY))).containsOnly(true);
    assertThat(shouldRead(missing, Expressions.notNull(CITY))).containsOnly(false);
  }

  @Test
  public void testUnshreddedValueInRowGroup() throws IOException {
    // the second row has a price that cannot be shredded as an int and is stored unshredded
    WrittenFile file =
        write(
            shredded("price", Variants.of(10)),
            variants(object("price", Variants.of(10)), object("price", Variants.of("ten"))));

    // the statistics of the shredded column do not include the unshredded value, so no row group
    // can be skipped
    assertThat(shouldRead(file, Expressions.greaterThan(PRICE, 100))).containsOnly(true);
    assertThat(shouldRead(file, Expressions.lessThan(PRICE, 1))).containsOnly(true);
  }

  @Test
  public void testExtractTypeMismatch() throws IOException {
    WrittenFile file =
        write(shredded("city", Variants.of("NYC")), variants(object("city", Variants.of("NYC"))));

    // the column is a string, so it cannot be compared with a long literal
    assertThat(shouldRead(file, Expressions.greaterThan(CITY_AS_LONG, 100L))).containsOnly(true);
  }

  @Test
  public void testExtractArray() throws IOException {
    ValueArray tags = Variants.array();
    tags.add(Variants.of("iceberg"));
    tags.add(Variants.of("parquet"));

    ShreddedObject row = Variants.object(META);
    row.put("tags", tags);

    WrittenFile file = write(shredded("tags", tags), variants(variant(row)));

    assertThat(shouldRead(file, Expressions.equal(TAGS, "iceberg"))).containsOnly(true);
  }

  @Test
  public void testMultipleRowGroups() throws IOException {
    List<Variant> rows = Lists.newArrayList();
    IntStream.range(0, 125).forEach(i -> rows.add(object("price", Variants.of(i))));
    IntStream.range(0, 125).forEach(i -> rows.add(object("price", Variants.of(1000 + i))));

    WrittenFile file =
        write(
            shredded("price", Variants.of(0)),
            builder -> builder.set(PARQUET_ROW_GROUP_SIZE_BYTES, "1"),
            rows);

    assertThat(file.rowGroups()).hasSizeGreaterThan(1);

    List<Boolean> shouldRead = shouldRead(file, Expressions.greaterThan(PRICE, 500));
    assertThat(shouldRead).contains(false, true);
  }

  static Stream<Arguments> typedComparisons() {
    return Stream.of(
        Arguments.of(Variants.of(10), Variants.of(20), "int", 5, 25),
        Arguments.of(Variants.of(10L), Variants.of(20L), "long", 5L, 25L),
        Arguments.of(Variants.of(10.5D), Variants.of(20.5D), "double", 5.0D, 25.0D),
        Arguments.of(Variants.of(10.5F), Variants.of(20.5F), "float", 5.0F, 25.0F),
        Arguments.of(
            Variants.ofIsoDate("2024-01-01"),
            Variants.ofIsoDate("2024-12-31"),
            "date",
            19000,
            21000),
        Arguments.of(
            Variants.of(new BigDecimal("10.25")),
            Variants.of(new BigDecimal("20.25")),
            "decimal(9, 2)",
            new BigDecimal("5.00"),
            new BigDecimal("25.00")),
        Arguments.of(
            Variants.ofUUID("f24f9b64-81fa-49d1-b74e-8c09a6e31c56"),
            Variants.ofUUID("f24f9b64-81fa-49d1-b74e-8c09a6e31c60"),
            "uuid",
            UUID.fromString("f24f9b64-81fa-49d1-b74e-8c09a6e31c00"),
            UUID.fromString("f24f9b64-81fa-49d1-b74e-8c09a6e31c99")));
  }

  @ParameterizedTest
  @MethodSource("typedComparisons")
  public void testTypedComparisons(
      VariantValue min, VariantValue max, String type, Object below, Object above)
      throws IOException {
    UnboundTerm<Object> term = Expressions.extract("var", "$.price", type);
    WrittenFile file =
        write(shredded("price", min), variants(object("price", min), object("price", max)));

    assertThat(shouldRead(file, Expressions.lessThan(term, below))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.greaterThan(term, above))).containsOnly(false);
    assertThat(shouldRead(file, Expressions.lessThan(term, above))).containsOnly(true);
  }

  @Test
  public void testAndWithColumnFilter() throws IOException {
    WrittenFile file =
        write(shredded("city", Variants.of("NYC")), variants(object("city", Variants.of("NYC"))));

    assertThat(shouldRead(file, Expressions.equal(CITY, "ZZZ"))).containsOnly(false);
    assertThat(
            shouldRead(
                file, Expressions.and(Expressions.equal("id", 0L), Expressions.equal(CITY, "ZZZ"))))
        .containsOnly(false);
    assertThat(
            shouldRead(
                file, Expressions.or(Expressions.equal("id", 0L), Expressions.equal(CITY, "ZZZ"))))
        .containsOnly(true);
  }

  private static List<Variant> variants(Variant... variants) {
    return ImmutableList.copyOf(variants);
  }

  private static Variant object(String name, VariantValue value) {
    ShreddedObject object = Variants.object(META);
    object.put(name, value);
    return variant(object);
  }

  private static Variant variant(VariantValue value) {
    return Variant.of(META, value);
  }

  private static VariantShreddingFunction shredded(String name, VariantValue value) {
    ShreddedObject sample = Variants.object(META);
    sample.put(name, value);
    return (fieldId, fieldName) -> ParquetVariantUtil.toParquetSchema(sample);
  }

  private static List<Boolean> shouldRead(WrittenFile file, Expression expr) {
    ParquetMetricsRowGroupFilter filter = new ParquetMetricsRowGroupFilter(SCHEMA, expr);
    List<Boolean> results = Lists.newArrayList();
    for (BlockMetaData rowGroup : file.rowGroups()) {
      results.add(filter.shouldRead(file.schema(), rowGroup));
    }

    return results;
  }

  private static WrittenFile write(VariantShreddingFunction shredding, List<Variant> variants)
      throws IOException {
    return write(shredding, builder -> {}, variants);
  }

  private static WrittenFile write(
      VariantShreddingFunction shredding,
      Consumer<Parquet.WriteBuilder> options,
      List<Variant> variants)
      throws IOException {
    OutputFile outputFile = new InMemoryOutputFile();
    Parquet.WriteBuilder builder =
        Parquet.write(outputFile)
            .schema(SCHEMA)
            .createWriterFunc(fileSchema -> InternalWriter.create(SCHEMA.asStruct(), fileSchema));

    if (shredding != null) {
      builder.variantShreddingFunc(shredding);
    }

    options.accept(builder);

    GenericRecord record = GenericRecord.create(SCHEMA);
    try (FileAppender<Record> writer = builder.build()) {
      for (int i = 0; i < variants.size(); i += 1) {
        record.setField("id", (long) i);
        record.setField("var", variants.get(i));
        writer.add(record);
      }
    }

    try (ParquetFileReader reader =
        ParquetFileReader.open(ParquetIO.file(outputFile.toInputFile()))) {
      return new WrittenFile(
          reader.getFileMetaData().getSchema(),
          ImmutableList.copyOf(reader.getFooter().getBlocks()));
    }
  }

  private static class WrittenFile {
    private final MessageType schema;
    private final List<BlockMetaData> rowGroups;

    private WrittenFile(MessageType schema, List<BlockMetaData> rowGroups) {
      this.schema = schema;
      this.rowGroups = rowGroups;
    }

    private MessageType schema() {
      return schema;
    }

    private List<BlockMetaData> rowGroups() {
      return rowGroups;
    }
  }
}
