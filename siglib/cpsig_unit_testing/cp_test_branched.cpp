/* Copyright 2026 Daniil Shmelev
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ========================================================================= */

#include "cp_test_helpers.h"
#include "branched_sig/branched_sig_cache.h"
#include "trees/coproduct.h"
#include "trees/tree.h"

TEST(treeTest, StoresLeafAndNestedMetadata) {
	TreeTable trees(3, TreeKind::Planar);
	const TreeId leaf_zero = trees.intern(0, {});
	const TreeId leaf_one = trees.intern(1, {});
	const TreeId branch = trees.intern(2, Forest{ leaf_zero, leaf_one });
	const TreeId nested = trees.intern(1, Forest{ branch });

	EXPECT_EQ(leaf_zero, 0);
	EXPECT_EQ(trees.tree(leaf_zero).node_count(), 1);
	EXPECT_DOUBLE_EQ(trees.tree(leaf_zero).tree_factorial(), 1.0);
	EXPECT_EQ(
		std::vector<TreeLabel>(
			trees.tree(branch).node_labels().begin(),
			trees.tree(branch).node_labels().end()),
		(std::vector<TreeLabel>{ 2, 0, 1 }));
	EXPECT_EQ(trees.tree(nested).node_count(), 4);
	EXPECT_DOUBLE_EQ(trees.tree(nested).tree_factorial(), 12.0);
	EXPECT_EQ(
		std::vector<TreeLabel>(
			trees.tree(nested).node_labels().begin(),
			trees.tree(nested).node_labels().end()),
		(std::vector<TreeLabel>{ 1, 2, 0, 1 }));
}

TEST(forestTest, SupportsCanonicalizationAndMetadata) {
	TreeTable trees(2, TreeKind::Planar);
	const TreeId leaf_zero = trees.intern(0, {});
	const TreeId leaf_one = trees.intern(1, {});
	const TreeId branch = trees.intern(0, Forest{ leaf_one });

	Forest forest{ branch };
	forest.append(Forest{ leaf_zero });
	EXPECT_EQ(forest, (Forest{ branch, leaf_zero }));
	EXPECT_EQ(forest.node_count(trees), 3);
	EXPECT_EQ(
		forest.node_labels(trees),
		(std::vector<TreeLabel>{ 0, 1, 0 }));

	Forest first{ leaf_one, leaf_zero };
	Forest second{ leaf_zero, leaf_one };
	first.canonicalize(TreeKind::NonPlanar);
	EXPECT_EQ(first, second);
	EXPECT_EQ(Forest::Hash{}(first), Forest::Hash{}(second));
}

TEST(treeTableTest, InternsAndSealsTrees) {
	TreeTable nonplanar(2, TreeKind::NonPlanar);
	const TreeId leaf_zero = nonplanar.intern(0, {});
	const TreeId leaf_one = nonplanar.intern(1, {});
	const TreeId first = nonplanar.intern(
		0, Forest{ leaf_one, leaf_zero });
	const TreeId second = nonplanar.intern(
		0, Forest{ leaf_zero, leaf_one });
	EXPECT_EQ(first, second);
	EXPECT_EQ(nonplanar.size(), 3);

	TreeTable planar(2, TreeKind::Planar);
	const TreeId planar_leaf_zero = planar.intern(0, {});
	const TreeId planar_leaf_one = planar.intern(1, {});
	EXPECT_NE(
		planar.intern(0, Forest{ planar_leaf_zero, planar_leaf_one }),
		planar.intern(0, Forest{ planar_leaf_one, planar_leaf_zero }));

	planar.seal();
	EXPECT_EQ(planar.intern(0, {}), planar_leaf_zero);
	EXPECT_THROW(planar.intern(1, Forest{ planar_leaf_zero }), std::runtime_error);
	EXPECT_THROW(planar.intern(2, {}), std::invalid_argument);
	EXPECT_THROW(planar.intern(0, Forest{ 99 }), std::out_of_range);

	TreeTable empty(1, TreeKind::Planar);
	std::vector<uint64_t> offsets;
	EXPECT_THROW(enumerate_trees(empty, UINT64_MAX, offsets), std::overflow_error);
}

TEST(treeCutTest, MatchesKnownBckAndMkwCuts) {
	TreeTable nonplanar(1, TreeKind::NonPlanar);
	const TreeId leaf = nonplanar.intern(0, {});
	const TreeId chain = nonplanar.intern(0, Forest{ leaf });
	const TreeId fork = nonplanar.intern(0, Forest{ leaf, leaf });
	std::vector<std::vector<TreeCut>> bck_cuts;
	std::vector<uint8_t> bck_ready;
	ensure_tree_cuts(fork, nonplanar, bck_cuts, bck_ready);
	ASSERT_EQ(bck_cuts[fork].size(), 3);
	EXPECT_EQ(bck_cuts[fork][0], (TreeCut{ Forest{ leaf, leaf }, leaf }));
	EXPECT_EQ(bck_cuts[fork][1], (TreeCut{ Forest{ leaf }, chain }));
	EXPECT_EQ(bck_cuts[fork][2], (TreeCut{ Forest{ leaf }, chain }));

	TreeTable planar(1, TreeKind::Planar);
	const TreeId planar_leaf = planar.intern(0, {});
	const TreeId planar_chain = planar.intern(0, Forest{ planar_leaf });
	const TreeId planar_fork = planar.intern(
		0, Forest{ planar_leaf, planar_leaf });
	std::vector<std::vector<TreeCut>> mkw_cuts;
	std::vector<uint8_t> mkw_ready;
	ensure_tree_cuts(planar_fork, planar, mkw_cuts, mkw_ready);
	ASSERT_EQ(mkw_cuts[planar_fork].size(), 2);
	EXPECT_EQ(
		mkw_cuts[planar_fork][0],
		(TreeCut{ Forest{ planar_leaf }, planar_chain }));
	EXPECT_EQ(
		mkw_cuts[planar_fork][1],
		(TreeCut{ Forest{ planar_leaf, planar_leaf }, planar_leaf }));
}

TEST(treeCutTest, CompleteAndSparseTablesGiveIdenticalCuts) {
	TreeTable complete(1, TreeKind::NonPlanar);
	std::vector<uint64_t> order_offsets;
	enumerate_trees(complete, 3, order_offsets);

	TreeTable sparse(1, TreeKind::NonPlanar);
	const TreeId leaf = sparse.intern(0, {});
	const TreeId chain = sparse.intern(0, Forest{ leaf });
	sparse.intern(0, Forest{ leaf, leaf });
	sparse.intern(0, Forest{ chain });

	ASSERT_EQ(complete.size(), sparse.size());
	std::vector<std::vector<TreeCut>> complete_cuts;
	std::vector<std::vector<TreeCut>> sparse_cuts;
	std::vector<uint8_t> complete_ready;
	std::vector<uint8_t> sparse_ready;
	for (TreeId tree = 0; tree < complete.size(); ++tree) {
		ensure_tree_cuts(tree, complete, complete_cuts, complete_ready);
		ensure_tree_cuts(tree, sparse, sparse_cuts, sparse_ready);
	}
	EXPECT_EQ(complete_cuts, sparse_cuts);
}

TEST(treeEnumerationTest, PreservesBckAndMkwBasisOrdering) {
	TreeTable trees(1, TreeKind::NonPlanar);
	std::vector<uint64_t> order_offsets;
	enumerate_trees(trees, 3, order_offsets);
	EXPECT_EQ(order_offsets, (std::vector<uint64_t>{ 0, 0, 1, 2, 4 }));
	EXPECT_EQ(trees.tree(0).children(), Forest{});
	EXPECT_EQ(trees.tree(1).children(), (Forest{ 0 }));
	EXPECT_EQ(trees.tree(2).children(), (Forest{ 0, 0 }));
	EXPECT_EQ(trees.tree(3).children(), (Forest{ 1 }));

	TreeTable planar_trees(1, TreeKind::Planar);
	std::vector<uint64_t> planar_offsets;
	enumerate_trees(planar_trees, 3, planar_offsets);
	const BranchedSigCache cache(1, 3, true);
	EXPECT_EQ(cache.basis_size(), 8);
	const std::vector<Forest> expected = {
		Forest{ 0 }, Forest{ 0, 0 }, Forest{ 1 }, Forest{ 0, 0, 0 },
		Forest{ 0, 1 }, Forest{ 1, 0 }, Forest{ 2 }, Forest{ 3 }
	};
	for (uint64_t index = 0; index < expected.size(); ++index) {
		const auto actual = cache.basis_forest(index);
		EXPECT_EQ(Forest(actual.begin(), actual.end()), expected[index]);
		EXPECT_EQ(
			cache.basis_node_count(index),
			expected[index].node_count(planar_trees));
	}
}

    TEST(branchedSigCombineTest, ChenIdentity) {
        uint64_t dimension = 2, max_nodes = 3;
        (void)prepare_branched_sig(dimension, max_nodes, false, false);

        std::vector<double> path1 = { 0., 0., 1., 0.5, 0.4, 2. };
        std::vector<double> path2 = { 0.4, 2., 6., 0.1, 2.3, 4.1 };
        std::vector<double> path = { 0., 0., 1., 0.5, 0.4, 2., 6., 0.1, 2.3, 4.1 };

        uint64_t bs_len = branched_sig_length(dimension, max_nodes);

        std::vector<double> bsig1(bs_len);
        (void)branched_sig_d(path1.data(), bsig1.data(), (uint64_t)1, dimension, 3, max_nodes, 1);

        std::vector<double> bsig2(bs_len);
        (void)branched_sig_d(path2.data(), bsig2.data(), (uint64_t)1, dimension, 3, max_nodes, 1);

        std::vector<double> true_bsig(bs_len);
        (void)branched_sig_d(path.data(), true_bsig.data(), (uint64_t)1, dimension, 5, max_nodes, 1);

        check_result_2(branched_sig_combine_d, bsig1, bsig2, true_bsig, (uint64_t)1, dimension, max_nodes, 1, false, true);
    }

    TEST(branchedSigCombineTest, BatchChenIdentity) {
        uint64_t dimension = 2, max_nodes = 3, batch_size = 2;
        (void)prepare_branched_sig(dimension, max_nodes, false, false);

        std::vector<double> path1 = {
            0., 0., 1., 0.5, 0.4, 2.,
            0., 0., 0.25, 0.25, 0.5, 0.5 };
        std::vector<double> path2 = {
            0.4, 2., 6., 0.1, 2.3, 4.1,
            0.5, 0.5, 1., 1., 0.75, 0.75 };
        std::vector<double> path = {
            0., 0., 1., 0.5, 0.4, 2., 6., 0.1, 2.3, 4.1,
            0., 0., 0.25, 0.25, 0.5, 0.5, 1., 1., 0.75, 0.75 };

        uint64_t bs_len = branched_sig_length(dimension, max_nodes);

        std::vector<double> bsig1(bs_len * batch_size);
        (void)branched_sig_d(path1.data(), bsig1.data(), batch_size, dimension, 3, max_nodes, 1);

        std::vector<double> bsig2(bs_len * batch_size);
        (void)branched_sig_d(path2.data(), bsig2.data(), batch_size, dimension, 3, max_nodes, 1);

        std::vector<double> true_bsig(bs_len * batch_size);
        (void)branched_sig_d(path.data(), true_bsig.data(), batch_size, dimension, 5, max_nodes, 1);

        check_result_2(branched_sig_combine_d, bsig1, bsig2, true_bsig, batch_size, dimension, max_nodes, 1, false, true);
    }

    TEST(branchedSigCombineTest, PackedBatchMatchesSingleAndInPlace) {
        constexpr uint64_t dimension = 3, max_nodes = 4, batch_size = 5;
        ASSERT_EQ(prepare_branched_sig(dimension, max_nodes, false, false), 0);
        const uint64_t length = branched_sig_length(dimension, max_nodes);

        auto check = [&]<typename T>(auto combine) {
            std::vector<T> left(batch_size * length);
            std::vector<T> right(batch_size * length);
            for (uint64_t b = 0; b < batch_size; ++b) {
                left[b * length] = static_cast<T>(1);
                right[b * length] = static_cast<T>(1);
                for (uint64_t k = 1; k < length; ++k) {
                    left[b * length + k] = static_cast<T>((b + 2 * k % 11) * 0.003);
                    right[b * length + k] = static_cast<T>((2 * b + 3 * k % 13) * -0.002);
                }
            }
            std::vector<T> expected(batch_size * length);
            for (uint64_t b = 0; b < batch_size; ++b) {
                ASSERT_EQ(combine(left.data() + b * length, right.data() + b * length,
                    expected.data() + b * length, 1, dimension, max_nodes, 1, false, true), 0);
            }
            std::vector<T> actual(batch_size * length);
            ASSERT_EQ(combine(left.data(), right.data(), actual.data(),
                batch_size, dimension, max_nodes, 1, false, true), 0);
            auto in_place = left;
            ASSERT_EQ(combine(in_place.data(), right.data(), in_place.data(),
                batch_size, dimension, max_nodes, 1, false, true), 0);
            for (uint64_t k = 0; k < expected.size(); ++k) {
                EXPECT_NEAR(actual[k], expected[k], static_cast<T>(1e-5));
                EXPECT_NEAR(in_place[k], expected[k], static_cast<T>(1e-5));
            }
        };

        check.template operator()<double>(branched_sig_combine_d);
        check.template operator()<float>(branched_sig_combine_f);
    }

    TEST(branchedSigCombineTest, ScalarTermFreeMatchesFullBatch) {
        const uint64_t dimension = 2;
        const uint64_t max_nodes = 3;
        const uint64_t batch_size = 2;
        const uint64_t length = 3;
        ASSERT_EQ(prepare_branched_sig(dimension, max_nodes, false, false), 0);

        const uint64_t full_length = branched_sig_length(dimension, max_nodes);
        const uint64_t tail_length = full_length - 1;
        const std::vector<double> path1 = {
            0., 0., 0.4, -0.1, 0.7, 0.2,
            0.1, 0.2, 0.5, 0.4, 0.2, 0.9
        };
        const std::vector<double> path2 = {
            0.2, -0.3, 0.8, 0.1, 0.6, 0.5,
            -0.4, 0.7, 0.3, 0.2, 0.9, -0.1
        };
        std::vector<double> full1(batch_size * full_length);
        std::vector<double> full2(batch_size * full_length);
        ASSERT_EQ(branched_sig_d(
            path1.data(), full1.data(), batch_size, dimension, length, max_nodes), 0);
        ASSERT_EQ(branched_sig_d(
            path2.data(), full2.data(), batch_size, dimension, length, max_nodes), 0);

        std::vector<double> tail1(batch_size * tail_length);
        std::vector<double> tail2(batch_size * tail_length);
        for (uint64_t b = 0; b < batch_size; ++b) {
            for (uint64_t i = 0; i < tail_length; ++i) {
                tail1[b * tail_length + i] = full1[b * full_length + i + 1];
                tail2[b * tail_length + i] = full2[b * full_length + i + 1];
            }
        }

        std::vector<double> full_out(batch_size * full_length);
        std::vector<double> tail_out(batch_size * tail_length);
        ASSERT_EQ(branched_sig_combine_d(
            full1.data(), full2.data(), full_out.data(),
            batch_size, dimension, max_nodes), 0);
        ASSERT_EQ(branched_sig_combine_d(
            tail1.data(), tail2.data(), tail_out.data(),
            batch_size, dimension, max_nodes, 1, false, false), 0);
        for (uint64_t b = 0; b < batch_size; ++b) {
            for (uint64_t i = 0; i < tail_length; ++i) {
                EXPECT_DOUBLE_EQ(
                    full_out[b * full_length + i + 1],
                    tail_out[b * tail_length + i]);
            }
        }

        std::vector<double> full_derivs(batch_size * full_length, 0.);
        std::vector<double> tail_derivs(batch_size * tail_length);
        for (uint64_t b = 0; b < batch_size; ++b) {
            for (uint64_t i = 0; i < tail_length; ++i) {
                tail_derivs[b * tail_length + i] = 0.2 * (i + 1) - 0.3 * b;
                full_derivs[b * full_length + i + 1] = tail_derivs[b * tail_length + i];
            }
        }
        std::vector<double> full_d1(batch_size * full_length);
        std::vector<double> full_d2(batch_size * full_length);
        std::vector<double> tail_d1(batch_size * tail_length);
        std::vector<double> tail_d2(batch_size * tail_length);
        ASSERT_EQ(branched_sig_combine_backprop_d(
            full1.data(), full2.data(), full_derivs.data(),
            full_d1.data(), full_d2.data(), batch_size, dimension, max_nodes), 0);
        ASSERT_EQ(branched_sig_combine_backprop_d(
            tail1.data(), tail2.data(), tail_derivs.data(),
            tail_d1.data(), tail_d2.data(),
            batch_size, dimension, max_nodes, 1, false, false), 0);
        for (uint64_t b = 0; b < batch_size; ++b) {
            for (uint64_t i = 0; i < tail_length; ++i) {
                EXPECT_DOUBLE_EQ(
                    full_d1[b * full_length + i + 1],
                    tail_d1[b * tail_length + i]);
                EXPECT_DOUBLE_EQ(
                    full_d2[b * full_length + i + 1],
                    tail_d2[b * tail_length + i]);
            }
        }
    }

    TEST(branchedSigCombineBackpropTest, FiniteDifference) {
        uint64_t dimension = 2, max_nodes = 3;
        (void)prepare_branched_sig(dimension, max_nodes, false, false);
        uint64_t bs_len = branched_sig_length(dimension, max_nodes);

        std::vector<double> path1 = { 0., 0., 1., 0.5, 0.4, 2. };
        std::vector<double> path2 = { 0.4, 2., 6., 0.1, 2.3, 4.1 };

        std::vector<double> bsig1(bs_len);
        (void)branched_sig_d(path1.data(), bsig1.data(), (uint64_t)1, dimension, 3, max_nodes, 1);
        std::vector<double> bsig2(bs_len);
        (void)branched_sig_d(path2.data(), bsig2.data(), (uint64_t)1, dimension, 3, max_nodes, 1);

        std::vector<double> derivs(bs_len);
        for (uint64_t i = 0; i < bs_len; ++i)
            derivs[i] = 0.3 * (i + 1) - 1.;

        std::vector<double> d_bsig1(bs_len);
        std::vector<double> d_bsig2(bs_len);
        (void)branched_sig_combine_backprop_d(bsig1.data(), bsig2.data(), derivs.data(),
            d_bsig1.data(), d_bsig2.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);

        double eps = 1e-7;
        for (uint64_t i = 0; i < 5 && i < bs_len; ++i) {
            double orig = bsig1[i];
            bsig1[i] = orig + eps;
            std::vector<double> out_plus(bs_len);
            (void)branched_sig_combine_d(bsig1.data(), bsig2.data(), out_plus.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);
            bsig1[i] = orig - eps;
            std::vector<double> out_minus(bs_len);
            (void)branched_sig_combine_d(bsig1.data(), bsig2.data(), out_minus.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);
            bsig1[i] = orig;

            double numerical = 0.;
            for (uint64_t j = 0; j < bs_len; ++j)
                numerical += derivs[j] * (out_plus[j] - out_minus[j]) / (2. * eps);
            EXPECT_TRUE(abs(numerical - d_bsig1[i]) < 1e-4);
        }

        for (uint64_t i = 0; i < 5 && i < bs_len; ++i) {
            double orig = bsig2[i];
            bsig2[i] = orig + eps;
            std::vector<double> out_plus(bs_len);
            (void)branched_sig_combine_d(bsig1.data(), bsig2.data(), out_plus.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);
            bsig2[i] = orig - eps;
            std::vector<double> out_minus(bs_len);
            (void)branched_sig_combine_d(bsig1.data(), bsig2.data(), out_minus.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);
            bsig2[i] = orig;

            double numerical = 0.;
            for (uint64_t j = 0; j < bs_len; ++j)
                numerical += derivs[j] * (out_plus[j] - out_minus[j]) / (2. * eps);
            EXPECT_TRUE(abs(numerical - d_bsig2[i]) < 1e-4);
        }
    }

    TEST(branchedSigCombineBackpropTest, ZeroDerivative) {
        uint64_t dimension = 2, max_nodes = 3;
        (void)prepare_branched_sig(dimension, max_nodes, false, false);
        uint64_t bs_len = branched_sig_length(dimension, max_nodes);

        std::vector<double> path1 = { 0., 0., 1., 0.5, 0.4, 2. };
        std::vector<double> path2 = { 0.4, 2., 6., 0.1, 2.3, 4.1 };
        std::vector<double> bsig1(bs_len);
        (void)branched_sig_d(path1.data(), bsig1.data(), (uint64_t)1, dimension, 3, max_nodes, 1);
        std::vector<double> bsig2(bs_len);
        (void)branched_sig_d(path2.data(), bsig2.data(), (uint64_t)1, dimension, 3, max_nodes, 1);

        std::vector<double> derivs(bs_len, 0.);
        std::vector<double> out1(bs_len);
        std::vector<double> out2(bs_len);
        (void)branched_sig_combine_backprop_d(bsig1.data(), bsig2.data(), derivs.data(),
            out1.data(), out2.data(), (uint64_t)1, dimension, max_nodes, 1, false, true);

        for (uint64_t i = 0; i < bs_len; ++i) {
            EXPECT_TRUE(abs(out1[i]) < DOUBLE_EPSILON);
            EXPECT_TRUE(abs(out2[i]) < DOUBLE_EPSILON);
        }
    }

    TEST(branchedLogSigLengthTest, MatchesExplicitWeightedLyndonEnumeration) {
        EXPECT_EQ(branched_log_sig_length(0, 3, true), 0);
        EXPECT_EQ(branched_log_sig_length(2, 0, true), 0);
        EXPECT_EQ(branched_log_sig_length(2, 3, false),
            branched_sig_length(2, 3, false) - 1);
        EXPECT_EQ(branched_log_sig_length(1, UINT64_MAX, true), 0);

        const std::vector<std::pair<uint64_t, uint64_t>> cases = {
            { 1, 1 }, { 1, 3 }, { 2, 3 }, { 3, 2 }
        };
        for (const auto& [dimension, max_nodes] : cases) {
            const BranchedSigCache cache(dimension, max_nodes, true);
            uint64_t expected = 0;
            for (uint64_t basis_idx = 0; basis_idx + 1 < cache.total_length; ++basis_idx) {
                const uint64_t start = cache.basis_forest_offsets[basis_idx];
                const uint64_t end = cache.basis_forest_offsets[basis_idx + 1];
                const word forest(
                    cache.basis_forest_data.begin() + static_cast<std::ptrdiff_t>(start),
                    cache.basis_forest_data.begin() + static_cast<std::ptrdiff_t>(end));
                expected += is_lyndon(forest);
            }
            EXPECT_EQ(branched_log_sig_length(dimension, max_nodes, true), expected);
        }
    }

    TEST(branchedLogSigMethodsTest, LyndonCoordinatesAndBasisProjection) {
        const uint64_t dimension = 2;
        const uint64_t max_nodes = 3;
        ASSERT_EQ(prepare_branched_log_sig(
            dimension, max_nodes, 2, true, false), 0);

        const uint64_t bsig_len = branched_sig_length(dimension, max_nodes, true);
        const uint64_t logsig_len = branched_log_sig_length(dimension, max_nodes, true);
        const std::vector<double> path = {
            0., 0., 0.2, -0.3, 0.7, 0.4, 0.5, 0.8
        };
        std::vector<double> bsig(bsig_len);
        ASSERT_EQ(branched_sig_d(
            path.data(), bsig.data(), 1, dimension, 4, max_nodes,
            1, false, false, 1., true, true), 0);

        std::vector<double> expanded(bsig_len);
        std::vector<double> method_one(logsig_len);
        std::vector<double> method_two(logsig_len);
        ASSERT_EQ(branched_sig_to_log_sig_d(
            bsig.data(), expanded.data(), 1, dimension, max_nodes,
            0, 1, true, true), 0);
        ASSERT_EQ(branched_sig_to_log_sig_d(
            bsig.data(), method_one.data(), 1, dimension, max_nodes,
            1, 1, true, true), 0);
        ASSERT_EQ(branched_sig_to_log_sig_d(
            bsig.data(), method_two.data(), 1, dimension, max_nodes,
            2, 1, true, true), 0);

        const BranchedSigCache cache(dimension, max_nodes, true);
        std::vector<word> lyndon_words;
        std::vector<uint64_t> lyndon_idx;
        std::vector<word> flat_words(cache.total_length);
        for (uint64_t basis_idx = 0; basis_idx + 1 < cache.total_length; ++basis_idx) {
            const uint64_t start = cache.basis_forest_offsets[basis_idx];
            const uint64_t end = cache.basis_forest_offsets[basis_idx + 1];
            word forest(
                cache.basis_forest_data.begin() + static_cast<std::ptrdiff_t>(start),
                cache.basis_forest_data.begin() + static_cast<std::ptrdiff_t>(end));
            flat_words[basis_idx + 1] = forest;
            if (is_lyndon(forest)) {
                lyndon_words.push_back(forest);
                lyndon_idx.push_back(basis_idx + 1);
            }
        }
        ASSERT_EQ(lyndon_idx.size(), logsig_len);
        for (uint64_t i = 0; i < logsig_len; ++i)
            EXPECT_NEAR(method_one[i], expanded[lyndon_idx[i]], 1e-12);

        SparseIntMatrix projection;
        std::unordered_map<word, uint64_t, WordHash> flat_idx;
        for (uint64_t i = 0; i < flat_words.size(); ++i)
            flat_idx[flat_words[i]] = i;
        lyndon_proj_matrix_from_words(
            projection,
            lyndon_words,
            cache.total_length,
            [&flat_idx](const word& w) {
                return flat_idx.at(w);
            },
            [&flat_words, &flat_idx](uint64_t i, uint64_t j, uint64_t) {
                return flat_idx.at(concatenate_words(flat_words.at(i), flat_words.at(j)));
            });
        for (uint64_t row = 0; row < logsig_len; ++row) {
            double reconstructed = method_two[row];
            for (const auto& entry : projection.rows[row])
                reconstructed += entry.val * method_two[entry.col];
            EXPECT_NEAR(reconstructed, method_one[row], 1e-12);
        }
    }

    TEST(branchedLogSigMethodsTest, BchForwardAndBackward) {
        const uint64_t dimension = 2;
        const uint64_t max_nodes = 3;
        const uint64_t length = 18;
        ASSERT_EQ(prepare_branched_log_sig(
            dimension, max_nodes, 2, true, false), 0);
        ASSERT_EQ(prepare_branched_log_sig(
            dimension, max_nodes, 3, true, false), 0);

        const uint64_t bsig_len = branched_sig_length(
            dimension, max_nodes, true);
        const uint64_t logsig_len = branched_log_sig_length(
            dimension, max_nodes, true);
        std::vector<double> path(length * dimension);
        for (uint64_t i = 0; i < path.size(); ++i)
            path[i] = 0.2 * std::sin(0.7 * i);
        std::vector<double> bsig(bsig_len);
        std::vector<double> expected(logsig_len);
        std::vector<double> actual(logsig_len);
        ASSERT_EQ(branched_sig_d(
            path.data(), bsig.data(), 1, dimension, length, max_nodes,
            1, false, false, 1., true, true), 0);
        ASSERT_EQ(branched_sig_to_log_sig_d(
            bsig.data(), expected.data(), 1, dimension, max_nodes,
            2, 1, true, true), 0);
        ASSERT_EQ(branched_log_sig_from_path_d(
            path.data(), actual.data(), 1, length, dimension,
            max_nodes, 1), 0);
        for (uint64_t i = 0; i < logsig_len; ++i)
            EXPECT_NEAR(actual[i], expected[i], 1e-12);

        std::vector<double> cotangent(logsig_len);
        for (uint64_t i = 0; i < logsig_len; ++i)
            cotangent[i] = 0.1 + static_cast<double>(i) / logsig_len;
        std::vector<double> path_derivs(path.size());
        ASSERT_EQ(branched_log_sig_from_path_backprop_d(
            cotangent.data(), path_derivs.data(), path.data(), 1,
            length, dimension, max_nodes, 1), 0);

        const double eps = 1e-6;
        std::vector<double> plus(logsig_len);
        std::vector<double> minus(logsig_len);
        for (uint64_t i = 0; i < path.size(); ++i) {
            path[i] += eps;
            ASSERT_EQ(branched_log_sig_from_path_d(
                path.data(), plus.data(), 1, length, dimension,
                max_nodes, 1), 0);
            path[i] -= 2. * eps;
            ASSERT_EQ(branched_log_sig_from_path_d(
                path.data(), minus.data(), 1, length, dimension,
                max_nodes, 1), 0);
            path[i] += eps;
            double numerical = 0.;
            for (uint64_t j = 0; j < logsig_len; ++j) {
                numerical += cotangent[j]
                    * (plus[j] - minus[j]) / (2. * eps);
            }
            EXPECT_NEAR(path_derivs[i], numerical, 1e-8);
        }
    }

TEST(branchedLogSigMethodsTest, BchEmptyBasisPreparation) {
    EXPECT_EQ(prepare_branched_log_sig(2, 0, 3, true, false), 0);
    EXPECT_EQ(prepare_branched_log_sig(0, 3, 3, true, false), 0);
    for (const auto [dimension, max_nodes] : { std::pair<uint64_t, uint64_t>{2, 0}, {0, 3} }) {
        EXPECT_EQ(branched_log_sig_combine_d(nullptr, nullptr, nullptr, 2, dimension, max_nodes), 0);
        EXPECT_EQ(branched_log_sig_combine_backprop_d(nullptr, nullptr, nullptr, nullptr, nullptr, 2, dimension, max_nodes), 0);
    }
}
