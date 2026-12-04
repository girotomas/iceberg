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
package org.apache.iceberg.variants;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.function.IntFunction;
import org.apache.iceberg.relocated.com.google.common.base.Preconditions;
import org.apache.iceberg.relocated.com.google.common.collect.ImmutableMap;
import org.apache.iceberg.relocated.com.google.common.collect.Lists;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.Blackhole;

/**
 * A benchmark that evaluates the performance of serializing and deserializing a variant object,
 * varying the number of fields, the share of shredded fields and the nesting depth.
 *
 * <p>"Shredded" here means Iceberg's in-memory {@link ShreddedObject}: fields set with {@link
 * ShreddedObject#put(String, VariantValue)} on top of a serialized object that holds the remaining
 * fields. It is not Parquet variant shredding.
 *
 * <p>Field values are a seeded random mix of strings, ints, doubles, booleans, UUIDs and decimals.
 * With nesting, some fields hold objects of {@link #NESTED_FIELD_COUNT} string fields.
 *
 * <p>To run this benchmark: <code>
 *   ./gradlew :iceberg-core:jmh
 *       -PjmhIncludeRegex=VariantSerializationBenchmark
 *       -PjmhOutputPath=benchmark/variant-serialization-benchmark-result.txt
 * </code>
 */
@Fork(1)
@State(Scope.Benchmark)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
public class VariantSerializationBenchmark {

  public enum Depth {
    Flat,
    /** Some fields hold an object of string fields. */
    Nested,
    /** Like Nested, but each nested object also holds a chain of DEEP_NEST_DEPTH objects. */
    DeepNesting
  }

  private static final int NESTED_FIELD_COUNT = 5;
  private static final int DEEP_NEST_DEPTH = 3;

  @Param({"0", "33", "67", "100"})
  private int shreddedPercent;

  @Param({"100", "500"})
  private int fieldCount;

  @Param({"Flat", "Nested", "DeepNesting"})
  private Depth depth;

  private VariantMetadata metadata;
  private List<String> fieldNames;
  private VariantValue[] fieldValues;
  private int shreddedFieldCount;

  // serialized object with the fields that are not shredded, null when all fields are shredded
  private VariantObject unshreddedObject;

  // reused output buffer, so that serialization is measured without allocation
  private ByteBuffer outputBuffer;
  private ShreddedObject preShreddedObject;
  private ByteBuffer marshalledVariant;
  private Random random;

  @Setup(Level.Trial)
  public void setupTrial() {
    random = new Random(0x1ceb1cebL);

    fieldNames = Lists.newArrayListWithCapacity(fieldCount);
    for (int i = 0; i < fieldCount; i++) {
      fieldNames.add("field_" + i);
    }
    ByteBuffer metaBuf = VariantTestUtil.createMetadata(fieldNames, true /* sorted */);
    metadata = VariantMetadata.from(metaBuf);
    boolean nested = depth != Depth.Flat;

    // more string factories than others bias the values towards strings
    List<IntFunction<VariantValue>> variantFactory = Lists.newArrayList();
    variantFactory.add(i -> Variants.of("string-" + i));
    variantFactory.add(i -> Variants.of("longer string-" + i));
    variantFactory.add(
        i -> Variants.of("a longer string assuming these will be more common #" + i));
    variantFactory.add(i -> Variants.of("a"));
    variantFactory.add(i -> Variants.of(random.nextInt()));
    variantFactory.add(i -> Variants.of(random.nextDouble()));
    variantFactory.add(i -> Variants.of(random.nextBoolean()));
    variantFactory.add(i -> Variants.ofUUID(new UUID(random.nextLong(), random.nextLong())));
    variantFactory.add(i -> Variants.of(new BigDecimal(new BigInteger(64, random))));
    if (nested) {
      // replaced by a nested object below
      variantFactory.add(i -> Variants.ofNull());
    } else {
      // keeps the share of the other value types the same as in the nested case
      variantFactory.add(i -> Variants.of(Integer.toString(i)));
    }

    fieldValues = new VariantValue[fieldCount];
    List<Integer> nullFields = Lists.newArrayList();
    List<String> stringFieldNames = Lists.newArrayList();
    for (int i = 0; i < fieldCount; i++) {
      VariantValue value = variantFactory.get(random.nextInt(variantFactory.size())).apply(i);
      fieldValues[i] = value;
      if (value.type() == PhysicalType.STRING) {
        stringFieldNames.add(fieldNames.get(i));
      } else if (value.type() == PhysicalType.NULL) {
        nullFields.add(i);
      }
    }

    if (nested) {
      Preconditions.checkState(
          stringFieldNames.size() > NESTED_FIELD_COUNT,
          "Not enough string fields for nested objects: %s",
          stringFieldNames.size());
      nullFields.forEach(
          index -> fieldValues[index] = buildNestedValue(index, stringFieldNames, DEEP_NEST_DEPTH));
    }

    shreddedFieldCount = fieldCount * shreddedPercent / 100;
    if (shreddedFieldCount < fieldCount) {
      unshreddedObject = buildSerializedObject(shreddedFieldCount, fieldCount, metaBuf);
    } else {
      unshreddedObject = null;
    }

    preShreddedObject = buildShreddedObject();
    int size = preShreddedObject.sizeInBytes();
    outputBuffer = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
    marshalledVariant = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
    preShreddedObject.writeTo(marshalledVariant, 0);
  }

  /**
   * Builds an object with {@link #NESTED_FIELD_COUNT} string fields. Field names are distinct names
   * taken from the top-level string fields, so they are in the shared metadata.
   */
  private VariantValue buildNestedValue(int index, List<String> stringFieldNames, int level) {
    boolean hasChild = depth == Depth.DeepNesting && level > 0;
    List<String> names = Lists.newArrayList(stringFieldNames);
    Collections.shuffle(names, random);

    ShreddedObject nested = Variants.object(metadata);
    for (int j = 0; j < NESTED_FIELD_COUNT; j++) {
      nested.put(names.get(j), Variants.of("nested_" + index + "_" + j));
    }

    if (hasChild) {
      nested.put(
          names.get(NESTED_FIELD_COUNT), buildNestedValue(index, stringFieldNames, level - 1));
    }

    return nested;
  }

  private VariantObject buildSerializedObject(int from, int to, ByteBuffer metaBuf) {
    ImmutableMap.Builder<String, VariantValue> builder = ImmutableMap.builder();
    for (int i = from; i < to; i++) {
      builder.put(fieldNames.get(i), fieldValues[i]);
    }
    Map<String, VariantValue> fields = builder.build();
    ByteBuffer valueBuf = VariantTestUtil.createObject(metaBuf, fields);
    return (VariantObject) Variants.value(metadata, valueBuf);
  }

  private ShreddedObject buildShreddedObject() {
    ShreddedObject shredded = Variants.object(metadata, unshreddedObject);
    for (int i = 0; i < shreddedFieldCount; i++) {
      shredded.put(fieldNames.get(i), fieldValues[i]);
    }
    return shredded;
  }

  @Benchmark
  public void serialize(Blackhole blackhole) {
    blackhole.consume(preShreddedObject.sizeInBytes());
    preShreddedObject.writeTo(outputBuffer, 0);
    blackhole.consume(outputBuffer);
  }

  @Benchmark
  public void deserialize(Blackhole blackhole) {
    VariantObject parsed = (VariantObject) Variants.value(metadata, marshalledVariant);
    for (String name : fieldNames) {
      blackhole.consume(parsed.get(name));
    }
  }

  @Benchmark
  public void roundTrip(Blackhole blackhole) {
    blackhole.consume(preShreddedObject.sizeInBytes());
    preShreddedObject.writeTo(outputBuffer, 0);
    VariantObject parsed = (VariantObject) Variants.value(metadata, outputBuffer);
    for (String name : fieldNames) {
      blackhole.consume(parsed.get(name));
    }
  }
}
